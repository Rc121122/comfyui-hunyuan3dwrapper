#include "rasterizer.h"
#include <fstream>
#include <unordered_map>
#include <vector>
#include <cmath> // For std::abs, std::min, std::max
#include <cstdio> // For printf

// --- Hierarchy Building Implementation (Defined only in this file) ---

// Inline helper functions (Defined only in this file)
// These should be in an anonymous namespace or marked static if only used within this file.
// Keeping them inline for now as in the original code, but putting definitions here.

inline int pos2key(float* p, int resolution) {
    int x = (p[0] * 0.5f + 0.5f) * resolution;
    int y = (p[1] * 0.5f + 0.5f) * resolution;
    int z = (p[2] * 0.5f + 0.5f) * resolution;
    // Add clamping to resolution boundaries
    x = std::max(0, std::min(resolution - 1, x));
    y = std::max(0, std::min(resolution - 1, y));
    z = std::max(0, std::min(resolution - 1, z));
    return (x * resolution + y) * resolution + z;
}

inline void key2pos(int key, int resolution, float* p) {
    int x = key / (resolution * resolution);
    int y = (key / resolution) % resolution;
    int z = key % resolution;
    p[0] = ((static_cast<float>(x) + 0.5f) / resolution - 0.5f) * 2.0f;
    p[1] = ((static_cast<float>(y) + 0.5f) / resolution - 0.5f) * 2.0f;
    p[2] = ((static_cast<float>(z) + 0.5f) / resolution - 0.5f) * 2.0f;
}

inline void key2cornerpos(int key, int resolution, float* p) {
    int x = key / (resolution * resolution);
    int y = (key / resolution) % resolution;
    int z = key % resolution;
    // Note: The offsets 0.75, 0.25, 0.75 seem specific. Keeping original logic.
    p[0] = ((static_cast<float>(x) + 0.75f) / resolution - 0.5f) * 2.0f;
    p[1] = ((static_cast<float>(y) + 0.25f) / resolution - 0.5f) * 2.0f;
    p[2] = ((static_cast<float>(z) + 0.75f) / resolution - 0.5f) * 2.0f;
}

inline float* pos_ptr(size_t l, size_t i, size_t j, torch::Tensor t) {
    float* pdata = t.data_ptr<float>();
    size_t height = t.size(1);
    size_t width = t.size(2);
    return &pdata[((l * height + i) * width + j) * 4];
}

struct Grid
{
    std::vector<int> seq2oddcorner;
    std::vector<int> seq2evencorner;
    std::vector<int> seq2grid;
    std::vector<int> seq2normal;
    std::vector<int> seq2neighbor;
    std::unordered_map<int, int> grid2seq;
    std::vector<int> downsample_seq;
    size_t num_origin_seq; // Use size_t for consistency
    int resolution;
    int stride;
};

inline void pos_from_seq(Grid& grid, size_t seq, float* p) {
    auto k = grid.seq2grid[seq]; // seq is size_t, grid2seq value is int
    key2pos(k, grid.resolution, p);
}

inline int fetch_seq(Grid& grid, size_t l, size_t i, size_t j, torch::Tensor pdata) {
    if (i >= pdata.size(1) || j >= pdata.size(2) || l >= pdata.size(0)) // Simplified bounds check (non-negative indices are implicit with size_t)
        return -1;
    float* p = pos_ptr(l, i, j, pdata);
    if (p[3] == 0.0f)
        return -1;
    auto key = pos2key(p, grid.resolution);
    auto it = grid.grid2seq.find(key);
    if (it == grid.grid2seq.end())
        return -1;
    return it->second; // Return the sequence index (int)
}

inline int fetch_last_seq(Grid& grid, size_t i, size_t j, torch::Tensor pdata) {
    size_t num_layers = pdata.size(0);
    int idx = -1; // Initialize to -1
    for (size_t l = 0; l < num_layers; ++l) { // Loop through all layers
        int current_idx = fetch_seq(grid, l, i, j, pdata);
        if (current_idx != -1) // If a valid seq is found at this layer
            idx = current_idx; // Update idx
        else // If no valid seq is found at this layer, break the loop
             break;
    }
    return idx;
}

inline int fetch_nearest_seq(Grid& grid, size_t i, size_t j, int dim, float d, torch::Tensor pdata) {
    float p[3];
    float min_dist = 1e10f; // Use float literal, initialize with a large value
    int best_idx = -1;
    size_t num_layers = pdata.size(0);
    for (size_t l = 0; l < num_layers; ++l) {
        int idx = fetch_seq(grid, l, i, j, pdata);
        if (idx == -1)
            continue; // Continue search if seq is invalid at this layer
        pos_from_seq(grid, (size_t)idx, p); // Cast idx to size_t
        float dist = std::abs(d - p[(dim + 2) % 3]);
        if (dist < min_dist) { // Use min_dist
            min_dist = dist;
            best_idx = idx;
        }
    }
    return best_idx;
}

inline int fetch_nearest_seq_layer(Grid& grid, size_t i, size_t j, int dim, float d, torch::Tensor pdata) {
    float p[3];
    float min_dist = 1e10f; // Use float literal
    int best_layer = -1;
    size_t num_layers = pdata.size(0);
    for (size_t l = 0; l < num_layers; ++l) {
        int idx = fetch_seq(grid, l, i, j, pdata);
        if (idx == -1)
            continue;
        pos_from_seq(grid, (size_t)idx, p); // Cast idx to size_t
        float dist = std::abs(d - p[(dim + 2) % 3]);
        if (dist < min_dist) { // Use min_dist
            min_dist = dist;
            best_layer = (int)l; // Store layer index as int
        }
    }
    return best_layer;
}

// Non-inline hierarchy building functions (Defined only in this file)

void FetchNeighbor(Grid& grid, size_t seq, float* pos, int dim, int boundary_info, std::vector<torch::Tensor>& view_layer_positions,
    int* output_indices)
{
    if (dim < 0 || (size_t)dim >= view_layer_positions.size()) {
        for (int k = 0; k < 9; ++k) output_indices[k] = -1;
        return;
    }

    auto t = view_layer_positions[dim];
    size_t height = t.size(1);
    size_t width = t.size(2);

    // Calculate center pixel coordinates (ci, cj) based on the view layer 'dim' and position 'pos'
    int ci = 0;
    int cj = 0;
    // Cast float result of division/addition to int for pixel coords
    if (dim == 0) {
        ci = static_cast<int>((pos[1]/2.0f+0.5f)*(float)height);
        cj = static_cast<int>((pos[0]/2.0f+0.5f)*(float)width);
    }
    else if (dim == 1) {
        ci = static_cast<int>((pos[1]/2.0f+0.5f)*(float)height);
        cj = static_cast<int>((pos[2]/2.0f+0.5f)*(float)width);
    }
    else { // dim == 2
        ci = static_cast<int>((-pos[2]/2.0f+0.5f)*(float)height);
        cj = static_cast<int>((pos[0]/2.0f+0.5f)*(float)width);
    }
    int stride = grid.stride;
    int top = 0;

    // Iterate through the 3x3 neighborhood centered at (ci, cj) with the given stride
    for (int ni = ci + stride; ni >= ci - stride; ni -= stride) {
        for (int nj = cj - stride; nj <= cj + stride; nj += stride) {
            int idx = -1;
            if (ni == ci && nj == cj) {
                idx = (int)seq; // The center is the current sequence
            } else if (!((size_t)ni >= height || (size_t)nj >= width || ni < 0 || nj < 0)) { // Check bounds carefully
                // Fetch neighbor sequence based on boundary_info flag
                if (boundary_info == -1) {
                    idx = fetch_seq(grid, 0, (size_t)ni, (size_t)nj, t);
                } else if (boundary_info == 1) {
                    idx = fetch_last_seq(grid, (size_t)ni, (size_t)nj, t);
                } else { // boundary_info == 0 or other values
                    idx = fetch_nearest_seq(grid, (size_t)ni, (size_t)nj, dim, pos[(dim + 2) % 3], t);
                }
            }
            output_indices[top] = idx;
            top += 1;
        }
    }
}

void DownsampleGrid(Grid& src, Grid& tar)
{
    src.downsample_seq.assign(src.seq2grid.size(), -1); // Use assign to resize and initialize
    tar.resolution = src.resolution / 2;
    tar.stride = src.stride * 2;
    float pos[3];
    std::vector<int> seq2normal_count; // Store counts for normal modes for downsampling

    // Clear target grid data structures
    tar.seq2grid.clear();
    tar.seq2normal.clear();
    tar.grid2seq.clear();

    for (size_t i = 0; i < src.seq2grid.size(); ++i) { // Use size_t
        key2pos(src.seq2grid[i], src.resolution, pos);
        // Calculate key in the target (downsampled) grid resolution
        int k = pos2key(pos, tar.resolution);
        size_t s; // Use size_t for index

        // If the downsampled key is not yet in the target grid
        auto it = tar.grid2seq.find(k);
        if (it == tar.grid2seq.end()) {
            s = tar.seq2grid.size() * 3; // Index for counts for the new sequence
            tar.grid2seq[k] = (int)tar.seq2grid.size(); // Assign new sequence index (store as int)
            tar.seq2grid.emplace_back(k); // Add key to sequence grid map
            // Initialize counts for normal modes (0, 1, 2) for this new sequence
            seq2normal_count.emplace_back(0);
            seq2normal_count.emplace_back(0);
            seq2normal_count.emplace_back(0);
        } else {
            s = it->second * 3; // Index for counts for existing sequence
        }
        // Increment the count for the normal direction of the source sequence
        if ((size_t)src.seq2normal[i] < 3) // Add bounds check
             seq2normal_count[s + src.seq2normal[i]] += 1;
        // Store the downsampled sequence index in the source grid (store as int)
        src.downsample_seq[i] = tar.grid2seq[k];
    }
    // Determine the dominant normal direction for each downsampled sequence
    tar.seq2normal.resize(seq2normal_count.size() / 3);
    for (size_t i = 0; i < seq2normal_count.size(); i += 3) { // Use size_t
        int t = 0; // Index of the dominant normal direction (0, 1, or 2)
        for (int j = 1; j < 3; ++j) {
            if (seq2normal_count[i + j] > seq2normal_count[i + t])
                t = j;
        }
        tar.seq2normal[i / 3] = t;
    }
}

void NeighborGrid(Grid& grid, std::vector<torch::Tensor> view_layer_positions, int v)
{
    // This function populates the seq2neighbor, seq2evencorner, and seq2oddcorner vectors for a given grid level.
    // It iterates through all valid points in the view layers (for a specific view 'v'),
    // finds their corresponding sequence in the grid, and fetches their neighbors.
    // It also identifies 'even' and 'odd' corners based on their pixel coordinates relative to the stride.

    // Initialize corner vectors for the current grid size (should be done before this function is called for padding)
    // grid.seq2evencorner.assign(grid.seq2grid.size(), 0);
    // grid.seq2oddcorner.assign(grid.seq2grid.size(), 0);
    // Initialize neighbor vector for the current grid size
    // grid.seq2neighbor.assign(grid.seq2grid.size() * 9, -1); // 9 neighbors per sequence

    // The corner/neighbor vectors should be pre-sized by build_hierarchy_impl

    std::unordered_set<int> visited_seq; // Use int for sequence index

    // Iterate through each view dimension (0, 1, 2 representing views along different axes)
    for (int vd = 0; vd < 3; ++vd) { // Iterate through view dimensions
        if (vd < 0 || (size_t)vd >= view_layer_positions.size()) continue;

        auto t = view_layer_positions[vd]; // Get the tensor for the current view dimension
        size_t num_layers = t.size(0);
        size_t height = t.size(1);
        size_t width = t.size(2);

        // Iterate through all pixels and layers in the current view dimension tensor
        for (size_t l = 0; l < num_layers; ++l) { // Use size_t
            for (size_t i = 0; i < height; ++i) { // Use size_t
                for (size_t j = 0; j < width; ++j) { // Use size_t
                    int seq = fetch_seq(grid, l, i, j, t);

                    if (seq == -1 || (size_t)seq >= grid.seq2grid.size()) // Add bounds check for seq
                        continue;

                    int dim_normal = grid.seq2normal[seq]; // Dominant normal dimension of the grid point

                     // Original code had `if (dim != v) continue;` here. This seems wrong if vd is the view being processed.
                     // The parameter `v` seems to be the view index being processed by the outer loop in build_hierarchy.
                     // Let's stick to the original structure where NeighborGrid is called 3 times with v=0,1,2.
                     // The check `if (dim_normal != v)` means we only process sequences whose dominant normal
                     // matches the current view direction `v` that NeighborGrid was called with.
                     if (dim_normal != v) // Only process sequences whose dominant normal aligns with the current view 'v'
                         continue;

                    // Get the position of the sequence
                    float pos[3];
                    pos_from_seq(grid, (size_t)seq, pos); // Cast seq to size_t

                    // Calculate center pixel coordinates (ci, cj) in the current view layer `vd` (which is `v` here)
                    int ci = 0;
                    int cj = 0;
                    if (v == 0) { // View along Y axis, maps XZ to image
                        ci = static_cast<int>((pos[1]/2.0f+0.5f)*(float)height);
                        cj = static_cast<int>((pos[0]/2.0f+0.5f)*(float)width);
                    }
                    else if (v == 1) { // View along X axis, maps YZ to image
                        ci = static_cast<int>((pos[1]/2.0f+0.5f)*(float)height);
                        cj = static_cast<int>((pos[2]/2.0f+0.5f)*(float)width);
                    }
                    else { // View along Z axis, maps XY to image
                        ci = static_cast<int>((-pos[2]/2.0f+0.5f)*(float)height);
                        cj = static_cast<int>((pos[0]/2.0f+0.5f)*(float)width);
                    }

                    // Identify corner types based on pixel coordinates and stride
                    if ((ci % (grid.stride * 2) < grid.stride) && (cj % (grid.stride * 2) >= grid.stride)) {
                        if ((size_t)seq < grid.seq2evencorner.size()) // Bounds check
                            grid.seq2evencorner[seq] = 1;
                    }

                    if ((ci % (grid.stride * 2) >= grid.stride) && (cj % (grid.stride * 2) < grid.stride)) {
                         if ((size_t)seq < grid.seq2oddcorner.size()) // Bounds check
                            grid.seq2oddcorner[seq] = 1;
                    }

                    // Determine boundary info based on current view (v) and layer (l)
                    bool is_boundary = false;
                    // Check boundary status only in the dominant normal's view layer
                    // The outer loop variable `l` is the layer index *in the current view tensor `t`* where `seq` was found.

                    if (l == 0 || l == num_layers - 1) {
                        is_boundary = true;
                    } else {
                        // Check if the next layer in this view tensor `t` has a point corresponding to this grid sequence `seq`.
                        // If the next layer doesn't have a point, it's a boundary.
                        int seq_next = fetch_seq(grid, l + 1, i, j, t);
                         // If the next layer doesn't map to a valid grid point OR maps to a *different* grid point,
                         // consider this a boundary in the dominant view.
                         if (seq_next == -1 || seq_next != seq) {
                            is_boundary = true;
                         }
                    }

                    int boundary_info = 0;
                    if (is_boundary) {
                        if (l == 0) // First layer boundary
                            boundary_info = -1;
                        else // Last layer boundary
                            boundary_info = 1;
                    }

                    // Fetch neighbors and fill the neighbor list for this sequence, but only do it once.
                    if (!visited_seq.count(seq)) {
                        visited_seq.insert(seq);
                         if ((size_t)seq * 9 < grid.seq2neighbor.size()) { // Bounds check for neighbor index
                             FetchNeighbor(grid, (size_t)seq, pos, dim_normal, boundary_info, view_layer_positions, &grid.seq2neighbor[seq * 9]);
                         }
                    }
                }
            }
        }
    }
}

void PadGrid(Grid& src, Grid& tar, std::vector<torch::Tensor>& view_layer_positions) {
    // This function adds padding points to the source grid based on 'odd' and 'even' corners
    // identified in the target (downsampled) grid.

    auto& downsample_seq = src.downsample_seq;
    auto& src_seq2evencorner = src.seq2evencorner;
    auto& src_seq2oddcorner = src.seq2oddcorner;

    int indices[9]; // Temporary array for neighbor indices

    // Create maps/vectors to track which downsampled grid points (in tar) have even/odd corners in the original source grid
    std::vector<int> mapped_even_corners(tar.seq2grid.size(), 0);
    std::vector<int> mapped_odd_corners(tar.seq2grid.size(), 0);

    // Iterate through the original points in the source grid (before padding)
    for (size_t i = 0; i < src.num_origin_seq; ++i) { // Use size_t
        if (i < downsample_seq.size()) { // Bounds check for downsample_seq
            int tar_seq = downsample_seq[i];
            if (tar_seq != -1 && (size_t)tar_seq < tar.seq2grid.size()) { // Check bounds defensively
                 if (i < src_seq2evencorner.size() && src_seq2evencorner[i] > 0) { // Check bounds defensively
                    mapped_even_corners[tar_seq] = 1;
                }
                if (i < src_seq2oddcorner.size() && src_seq2oddcorner[i] > 0) { // Check bounds defensively
                    mapped_odd_corners[tar_seq] = 1;
                }
            }
        }
    }

    auto& tar_seq2normal = tar.seq2normal;
    auto& tar_seq2grid = tar.seq2grid;

    // Iterate through the sequences in the target (downsampled) grid
    for (size_t i = 0; i < tar_seq2grid.size(); ++i) { // Use size_t
        // If a target grid point does *not* have both even and odd corners represented by original source points
        if (mapped_even_corners[i] == 1 && mapped_odd_corners[i] == 1)
            continue;

        auto k = tar_seq2grid[i];
        float p[3];
        key2cornerpos(k, tar.resolution, p); // Position for the potential padding point

        // Calculate the key for this padding position in the source resolution
        int src_key = pos2key(p, src.resolution);

        // If a point with this key does not exist in the source grid yet (it's a potential padding point)
        auto it = src.grid2seq.find(src_key);
        if (it == src.grid2seq.end()) {
            size_t seq = src.seq2grid.size(); // New sequence index (use size_t initially)
            src.grid2seq[src_key] = (int)seq; // Store as int in map
            src.seq2grid.emplace_back(src_key);

            // Add corner flags for the new padding point
            src.seq2evencorner.emplace_back((mapped_even_corners[i] == 0));
            src.seq2oddcorner.emplace_back((mapped_odd_corners[i] == 0));

            // Assign the dominant normal from the corresponding target grid point
             if (i < tar_seq2normal.size()) // Bounds check
                 src.seq2normal.emplace_back(tar_seq2normal[i]);
             else
                 src.seq2normal.emplace_back(0); // Default if out of bounds

            // Fetch neighbors for this new padding point
             if ((size_t)tar_seq2normal[i] < 3 && seq * 9 < src.seq2neighbor.size()) { // Bounds check for dim and neighbor index
                // Need to grow seq2neighbor before fetching
                src.seq2neighbor.resize((seq + 1) * 9, -1);
                 FetchNeighbor(src, seq, p, tar_seq2normal[i], 0, view_layer_positions, &src.seq2neighbor[seq * 9]);
             } else {
                 // Handle case where padding point cannot get neighbors (e.g., invalid normal or size)
                 src.seq2neighbor.resize((seq + 1) * 9, -1);
             }
            // Store the downsampling mapping for the new padding point (it maps to the target point 'i')
            src.downsample_seq.emplace_back((int)i); // Store as int
        } else {
            // If a point with this key *does* exist (e.g., it was added as padding from a different target point),
            // update its corner flags if necessary.
            int seq = it->second; // Get existing int sequence index
            if (mapped_even_corners[i] == 0 && (size_t)seq < src_seq2evencorner.size() ) // Check bounds
                src.seq2evencorner[seq] = 1;
            if (mapped_odd_corners[i] == 0 && (size_t)seq < src_seq2oddcorner.size()) // Check bounds
                src.seq2oddcorner[seq] = 1;
        }
    }
}

// Internal implementation function
std::vector<std::vector<torch::Tensor>> build_hierarchy_impl(std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals,
    std::vector<torch::Tensor>* view_layer_feats_ptr,
    int num_level, int resolution, int feat_channel)
{
    if (view_layer_positions.size() != 3 || num_level < 1) {
        printf("Alert! We require 3 view layers and at least 1 level! (%zu %d)\n", view_layer_positions.size(), num_level);
        return {{},{},{},{},{},{}};
    }

    std::vector<Grid> grids; // Stores grid information for each level
    grids.resize(num_level);

    std::vector<float> seq2pos; // Positions for level 0 (initially only original points)
    std::vector<float> seq2feat; // Features for level 0 (initially only original points)

    // Initialize the finest grid level (level 0)
    auto& seq2grid = grids[0].seq2grid;
    auto& seq2normal = grids[0].seq2normal;
    auto& grid2seq = grids[0].grid2seq;
    grids[0].resolution = resolution; // Finest resolution
    grids[0].stride = 1; // Finest stride

    // Determine feature channel if not provided
     if (view_layer_feats_ptr && !view_layer_feats_ptr->empty() && (*view_layer_feats_ptr)[0].defined()) {
         feat_channel = (*view_layer_feats_ptr)[0].size(3);
     }

    // Populate the initial level 0 grid with points from view layers
    for (int v = 0; v < 3; ++v) { // Iterate through each view dimension
        if (v < 0 || (size_t)v >= view_layer_positions.size()) continue;

        size_t num_layers = view_layer_positions[v].size(0);
        size_t height = view_layer_positions[v].size(1);
        size_t width = view_layer_positions[v].size(2);

        float* data_pos = view_layer_positions[v].data_ptr<float>();
        float* data_normal = view_layer_normals[v].data_ptr<float>();
        float* data_feat = (view_layer_feats_ptr && (size_t)v < view_layer_feats_ptr->size() && (*view_layer_feats_ptr)[v].defined()) ? (*view_layer_feats_ptr)[v].data_ptr<float>() : nullptr;

        for (size_t l = 0; l < num_layers; ++l) { // Use size_t
            for (size_t i = 0; i < height; ++i) { // Use size_t
                for (size_t j = 0; j < width; ++j) { // Use size_t
                    float* p = &data_pos[(l * height * width + i * width + j) * 4];
                    // Add bounds check for normal and feat access
                    if (l * height * width + i * width + j >= view_layer_normals[v].numel() / 3) continue;
                    float* n = &data_normal[(l * height * width + i * width + j) * 3];
                    float* f = nullptr;
                    if (data_feat != nullptr && l * height * width + i * width + j < (*view_layer_feats_ptr)[v].numel() / feat_channel) {
                         f = &data_feat[(l * height * width + i * width + j) * feat_channel];
                    }

                    if (p[3] == 0.0f) // Skip invalid points (w = 0)
                        continue;

                    // Calculate grid key for the point's position at the finest resolution
                    auto k = pos2key(p, resolution);

                    // If this grid key is not yet in the level 0 grid
                     auto it = grid2seq.find(k);
                    if (it == grid2seq.end()) {
                        // Add a new sequence for this grid point
                        int dim = 0; // Determine the dominant normal direction
                        for (int d = 0; d < 3; ++d) {
                            if (std::abs(n[d]) > std::abs(n[dim]))
                                dim = d;
                        }
                        // Mapping from normal direction to dominant view index (0, 1, 2)
                        // Original code used (dim + 1) % 3. Let's keep this logic.
                        // Normal x (dim 0) -> View 1 (YZ plane)
                        // Normal y (dim 1) -> View 2 (XZ plane)
                        // Normal z (dim 2) -> View 0 (XY plane)
                        dim = (dim + 1) % 3;

                        size_t seq = seq2grid.size(); // New sequence index (use size_t initially)
                        grid2seq[k] = (int)seq; // Store as int in map
                        seq2grid.emplace_back(k); // Store grid key

                        // Store position (xyz) for the new sequence
                        seq2pos.push_back(p[0]);
                        seq2pos.push_back(p[1]);
                        seq2pos.push_back(p[2]);

                        // Store features if available
                        if (f != nullptr) {
                            for (int c = 0; c < feat_channel; ++c) {
                                seq2feat.emplace_back(f[c]);
                            }
                        }
                        // Store the dominant normal dimension for the sequence
                        seq2normal.emplace_back(dim);
                    }
                }
            }
        }
    }

    // Downsample grids to create hierarchy levels
    for (int i = 0; i < num_level - 1; ++i) {
        DownsampleGrid(grids[i], grids[i + 1]);
    }

    // Calculate neighbors and identify corners for each grid level
    for (int l = 0; l < num_level; ++l) {
        grids[l].seq2neighbor.assign(grids[l].seq2grid.size() * 9, -1); // Resize neighbor vector
        grids[l].seq2evencorner.assign(grids[l].seq2grid.size(), 0);
        grids[l].seq2oddcorner.assign(grids[l].seq2grid.size(), 0);
        grids[l].num_origin_seq = grids[l].seq2grid.size(); // Store size before padding

        // Calculate neighbors and corners for each view direction (0, 1, 2)
        for (int v = 0; v < 3; ++v) {
             NeighborGrid(grids[l], view_layer_positions, v); // Pass the view index `v`
        }
    }

    // Pad grids starting from the second finest level up to the finest
    for (int i = num_level - 2; i >= 0; --i) {
        PadGrid(grids[i], grids[i + 1], view_layer_positions);
    }

    // Add positions and features for the newly added padding points in level 0
    // Padding points have zero features in the original implementation.
    for (size_t i = grids[0].num_origin_seq; i < grids[0].seq2grid.size(); ++i) { // Use size_t
        int k = grids[0].seq2grid[i];
        float p[3];
        key2pos(k, grids[0].resolution, p);
        seq2pos.push_back(p[0]);
        seq2pos.push_back(p[1]);
        seq2pos.push_back(p[2]);

        // Add zero features for padding points
        if (feat_channel > 0) {
            for (int c = 0; c < feat_channel; ++c) {
                seq2feat.emplace_back(0.0f); // Use float literal
            }
        }
    }

    // Prepare output tensors
    auto int64_options = torch::TensorOptions().dtype(torch::kInt64).requires_grad(false);
    auto float_options = torch::TensorOptions().dtype(torch::kFloat32).requires_grad(false);

    std::vector<std::vector<torch::Tensor>> result;

    // texture_positions: { [seq_count, 3] float (xyz), [seq_count] float (is_original) }
    std::vector<torch::Tensor> texture_positions_list;
    texture_positions_list.emplace_back(torch::zeros({(long long)seq2pos.size() / 3, 3}, float_options));
    texture_positions_list.emplace_back(torch::zeros({(long long)seq2pos.size() / 3}, float_options));
    memcpy(texture_positions_list[0].data_ptr<float>(), seq2pos.data(), sizeof(float) * seq2pos.size());
    float* is_original_ptr = texture_positions_list[1].data_ptr<float>();
    for (size_t i = 0; i < grids[0].seq2grid.size(); ++i) { // Use size_t
        is_original_ptr[i] = (i < grids[0].num_origin_seq) ? 1.0f : 0.0f; // Use float literal
    }
    result.emplace_back(texture_positions_list);

    // texture_feats: { [seq_count, feat_channel] float } (optional)
    std::vector<torch::Tensor> texture_feats_list;
    if (feat_channel > 0) {
        texture_feats_list.emplace_back(torch::zeros({(long long)seq2feat.size() / feat_channel, feat_channel}, float_options));
        memcpy(texture_feats_list[0].data_ptr<float>(), seq2feat.data(), sizeof(float) * seq2feat.size());
    }
    result.emplace_back(texture_feats_list);

    // grid_neighbors: List of [level_seq_count, 9] int64 tensors - num_level tensors
    std::vector<torch::Tensor> grid_neighbors_list(num_level);
    for (int i = 0; i < num_level; ++i) {
        grid_neighbors_list[i] = torch::zeros({(long long)grids[i].seq2grid.size(), 9}, int64_options);
        int64_t* nptr = grid_neighbors_list[i].data_ptr<int64_t>();
        for (size_t j = 0; j < grids[i].seq2neighbor.size(); ++j) { // Use size_t
            nptr[j] = grids[i].seq2neighbor[j]; // Store int index as int64_t
        }
    }
    result.emplace_back(grid_neighbors_list);

    // grid_downsamples: List of [level_seq_count] int64 tensors - num_level-1 tensors
    std::vector<torch::Tensor> grid_downsamples_list(num_level > 1 ? num_level - 1 : 0);
     for (int i = 0; i < num_level - 1; ++i) {
         if (i < grids.size()) { // Bounds check
            grid_downsamples_list[i] = torch::zeros({(long long)grids[i].downsample_seq.size()}, int64_options);
            int64_t* dptr = grid_downsamples_list[i].data_ptr<int64_t>();
            for (size_t j = 0; j < grids[i].downsample_seq.size(); ++j) { // Use size_t
                dptr[j] = grids[i].downsample_seq[j]; // Store int index as int64_t
            }
         }
    }
    result.emplace_back(grid_downsamples_list);

     // grid_evencorners: List of [level_seq_count] int64 tensors - num_level tensors
    std::vector<torch::Tensor> grid_evencorners_list(num_level);
     for (int i = 0; i < num_level; ++i) {
         if (i < grids.size()) { // Bounds check
            grid_evencorners_list[i] = torch::zeros({(long long)grids[i].seq2evencorner.size()}, int64_options);
            int64_t* cptr = grid_evencorners_list[i].data_ptr<int64_t>();
            for (size_t j = 0; j < grids[i].seq2evencorner.size(); ++j) { // Use size_t
                cptr[j] = grids[i].seq2evencorner[j]; // Store int as int64_t
            }
         }
    }
    result.emplace_back(grid_evencorners_list);

     // grid_oddcorners: List of [level_seq_count] int64 tensors - num_level tensors
    std::vector<torch::Tensor> grid_oddcorners_list(num_level);
     for (int i = 0; i < num_level; ++i) {
         if (i < grids.size()) { // Bounds check
            grid_oddcorners_list[i] = torch::zeros({(long long)grids[i].seq2oddcorner.size()}, int64_options);
            int64_t* cptr = grid_oddcorners_list[i].data_ptr<int64_t>();
            for (size_t j = 0; j < grids[i].seq2oddcorner.size(); ++j) { // Use size_t
                cptr[j] = grids[i].seq2oddcorner[j]; // Store int as int64_t
            }
         }
    }
    result.emplace_back(grid_oddcorners_list);

    return result;
}

// PYBIND11 exported functions (Defined only in this file)

std::vector<std::vector<torch::Tensor>> build_hierarchy(std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals, int num_level, int resolution)
{
    // Call implementation without features
    return build_hierarchy_impl(view_layer_positions, view_layer_normals, nullptr, num_level, resolution, 0);
}

std::vector<std::vector<torch::Tensor>> build_hierarchy_with_feat(
    std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals,
    std::vector<torch::Tensor> view_layer_feats,
    int num_level, int resolution)
{
    // Call implementation with features
     int feat_channel = 0;
     if (!view_layer_feats.empty() && view_layer_feats[0].defined()) {
         feat_channel = view_layer_feats[0].size(3);
     }
    return build_hierarchy_impl(view_layer_positions, view_layer_normals, &view_layer_feats, num_level, resolution, feat_channel);
}
