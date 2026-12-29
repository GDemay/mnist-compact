#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// Each window measures four edge directions, enclosed space and ink.
// Pixel values are intensities, 0 for paper and 255 for ink.
inline void measure(const std::uint8_t *pixels, int columns, float (*out)[6], int rows, float stepx, float stepy, float width, int smooth, float turn) {
    constexpr int n = 28, size = n * n;
    double mass = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0, cross = 0;
    for (int i = 0; i < size; ++i) {
        const int x = i % n, y = i / n, a = pixels[i];
        mass += a;
        x1 += a * x;
        y1 += a * y;
        x2 += a * x * x;
        y2 += a * y * y;
        cross += a * x * y;
    }
    const double m = std::max(mass, 1.);
    const double cx = x1 / m, cy = y1 / m, sy2 = std::max(1., y2 / m - cy * cy);
    const double skew = (cross / m - cx * cy) / sy2;
    const double sx = std::sqrt(std::max(5., x2 / m - cx * cx - skew * skew * sy2));
    const double sy = std::sqrt(sy2);

    // Smooth by one short diffusion step. Flood the background from the
    // border. The difference between the spill level and ink measures holes.
    float ink[size] = {}, level[size] = {};
    for (int y = 1; y < n - 1; ++y)
        for (int x = 1; x < n - 1; ++x) {
            const int i = y * n + x;
            ink[i] = !smooth? pixels[i] : (12 * pixels[i] + pixels[i - 1] + pixels[i + 1] + pixels[i - n] +
                      pixels[i + n]) /
                     16.f;
            level[i] = 255;
        }
    bool changed;
    do {
        changed = false;
        for (int pass : {1, -1}) {
            for (int i = (pass == 1 ? n + 1 : size - n - 2); i >= n + 1 && i < size - n - 1;
                 i += pass) {
                float v = std::max(ink[i], std::min(level[i - pass], level[i - pass * n]));
                if (level[i] > v) {
                    level[i] = v;
                    changed = true;
                }
            }
        }
    } while (changed);

    const int count = columns * rows;
    for (int c = 0; c < count; ++c)
        std::fill_n(out[c], 6, 0.f);
    for (int y = 1; y < n - 1; ++y)
        for (int x = 1; x < n - 1; ++x) {
            const int i = y * n + x;
            const double dx = ink[i + 1] - ink[i - 1], dy = ink[i + n] - ink[i - n];
            if (!level[i] && !dx && !dy)
                continue;
            // Deskew the gradient, then rotate the axes by atan(1/3).
            const double a = dx * sx, b = (dy + skew * dx) * sy;
            const float u = (turn * a + b) / std::sqrt(1.+turn*turn), v = (turn * b - a) / std::sqrt(1.+turn*turn);
            const float diff = std::abs(u) - std::abs(v);
            float values[6] = {std::max(diff, 0.f),     0,         std::max(-diff, 0.f), 0,
                               4 * (level[i] - ink[i]), 2 * ink[i]};
            values[u * v > 0 ? 1 : 3] = std::sqrt(2.f) * std::min(std::abs(u), std::abs(v));
            const float px = (x - cx - skew * (y - cy)) / sx, py = (y - cy) / sy;
            for (int row = 0; row < rows; ++row) {
                float wy = 1 - std::abs(py - (row - (rows-1)*.5f) * stepy) / width;
                if (wy <= 0)
                    continue;
                for (int col = 0; col < columns; ++col) {
                    float center =
                        (col - (columns-1)*.5f) * stepx;
                    float wx = 1 - std::abs(px - center) / width;
                    if (wx <= 0)
                        continue;
                    for (int j = 0; j < 6; ++j)
                        out[row * columns + col][j] += wx * wy * values[j];
                }
            }
        }
}
