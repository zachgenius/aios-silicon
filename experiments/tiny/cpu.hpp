#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

// Fixed-shape, little-endian FP32 reference for the single stories260K checkpoint.
namespace tiny {
constexpr int dim = 64, hidden = 172, layers = 5, heads = 8, kv_heads = 4;
constexpr int width = dim / heads, kv = width * kv_heads, vocab = 512, context = 512;

template<class T> void read(std::istream& in, T& value) {
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("missing or truncated fixture");
}

template<int n> using Vec = std::array<float, n>;
template<int rows, int cols> using Mat = std::array<Vec<cols>, rows>;

struct Weights {
    Mat<vocab, dim> embed;
    Vec<dim> pre_attn[layers];
    Mat<dim, dim> q[layers];
    Mat<kv, dim> k[layers], v[layers];
    Mat<dim, dim> out[layers];
    Vec<dim> pre_ffn[layers];
    Mat<hidden, dim> gate[layers];
    Mat<dim, hidden> down[layers];
    Mat<hidden, dim> up[layers];
    Vec<dim> final_norm;
};

inline void load(Weights& w, const std::string& path) {
    static_assert(sizeof(Weights) == 260032 * 4);
    std::ifstream in(path, std::ios::binary);
    std::array<int32_t,7> header, expected{dim, hidden, layers, heads, kv_heads, vocab, context};
    read(in, header);
    if (header != expected) throw std::runtime_error("incompatible checkpoint");
    read(in, w);
    // The v0 file ends with legacy rotary tables. Recompute rotations below.
    in.ignore(context * width * sizeof(float));
    if (in.gcount() != context * width * sizeof(float) || in.peek() != EOF)
        throw std::runtime_error("wrong checkpoint length");
}

template<size_t n> float dot(const float* a, const float* b) {
    float acc = 0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

template<size_t r, size_t c>
std::array<float, r> project(const std::array<std::array<float,c>,r>& w,
                             const std::array<float,c>& x) {
    std::array<float, r> y;
    for (size_t i = 0; i < r; ++i) y[i] = dot<c>(w[i].data(), x.data());
    return y;
}

inline Vec<dim> normalize(Vec<dim> x, const Vec<dim>& gain) {
    float inv = 1.f / std::sqrt(dot<dim>(x.data(), x.data()) / dim + 1e-5f);
    for (int j = 0; j < dim; ++j) x[j] = (x[j] * inv) * gain[j];
    return x;
}

template<size_t n> void rotate_pairs(std::array<float,n>& x, int pos) {
    for (size_t j = 0; j < n; j += 2) {
        float angle = pos * (1.f / std::pow(10000.f, float(j % width) / width));
        float c = std::cos(angle), s = std::sin(angle);
        float a = x[j], b = x[j+1];
        x[j] = c * a - s * b;
        x[j+1] = s * a + c * b;
    }
}

struct Cache {
    Mat<context, kv> keys, values;

    Vec<dim> attend(const Vec<dim>& query, int pos) const {
        Vec<dim> result{};
        Vec<context> prob;
        for (int h = 0; h < heads; ++h) {
            const int offset = (h / (heads / kv_heads)) * width;
            for (int t = 0; t <= pos; ++t)
                prob[t] = dot<width>(&query[h*width], &keys[t][offset]) / std::sqrt(float(width));
            float peak = *std::max_element(prob.begin(), prob.begin()+pos+1);
            float mass = 0;
            for (int t = 0; t <= pos; ++t) {
                prob[t] = std::exp(prob[t] - peak);
                mass += prob[t];
            }
            for (int t = 0; t <= pos; ++t)
                for (int j = 0; j < width; ++j)
                    result[h*width+j] += (prob[t]/mass) * values[t][offset+j];
        }
        return result;
    }
};

class Decoder {
    const Weights& w;
    Cache caches[layers];
    int pos = 0;
public:
    explicit Decoder(const Weights& weights) : w(weights) {}

    // Every active row is overwritten before it can be read on the next request.
    void reset() { pos = 0; }

    Vec<vocab> step(int token) {
        if (token < 0 || token >= vocab || pos >= context)
            throw std::out_of_range("invalid token or full context");
        auto x = w.embed[token];
        for (int l = 0; l < layers; ++l) {
            auto& cache = caches[l];
            auto input = normalize(x, w.pre_attn[l]);
            auto q = project(w.q[l], input);
            cache.keys[pos] = project(w.k[l], input);
            cache.values[pos] = project(w.v[l], input);
            rotate_pairs(q, pos);
            rotate_pairs(cache.keys[pos], pos);
            auto attn = project(w.out[l], cache.attend(q, pos));
            for (int i = 0; i < dim; ++i) x[i] += attn[i];

            input = normalize(x, w.pre_ffn[l]);
            auto gate = project(w.gate[l], input);
            auto up = project(w.up[l], input);
            for (int i = 0; i < hidden; ++i)
                up[i] *= gate[i] * (1.f / (1.f + std::exp(-gate[i])));
            auto delta = project(w.down[l], up);
            for (int i = 0; i < dim; ++i) x[i] += delta[i];
        }
        ++pos;
        return project(w.embed, normalize(x, w.final_norm));
    }
};
} // namespace tiny
