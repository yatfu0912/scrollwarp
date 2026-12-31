// Optional fused evaluation of the local polynomial and its rounding guard.
// Coefficients and exact fallbacks are shared with the NumPy path.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Size = py::ssize_t;

namespace {

const double* checked(const Array& a, std::initializer_list<Size> shape) {
    if (a.ndim() != static_cast<Size>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), a.shape())) {
        throw py::value_error("unexpected quadratic coefficient shape");
    }
    return a.data();
}

py::tuple grid(const std::array<Array, 3>& axes,
               const Array& base, const Array& grad, const Array& quad,
               const Array& cubic, const Array& guard,
               const Array& near, const Array& weights, const Array& src) {
    for (const auto& axis : axes) {
        if (axis.ndim() != 1 || axis.size() < 1 || axis.size() > 4096) {
            throw py::value_error("expected nonempty 1D tile axes of length <= 4096");
        }
    }
    const Size nx = axes[0].size(), ny = axes[1].size(), nz = axes[2].size();
    if (static_cast<double>(nx) * ny * nz > (1 << 26)) {
        throw py::value_error("use smaller output tiles");
    }
    const auto x = axes[0].data(), y = axes[1].data(), z = axes[2].data();
    const auto b = checked(base, {3}), g = checked(grad, {3, 3});
    const auto q = checked(quad, {3, 3, 3}), c = checked(cubic, {3});
    const auto eps = checked(guard, {3}), step = checked(src, {3});
    if (near.ndim() != 2) throw py::value_error("expected a matrix of nearby controls");
    const Size count = near.shape(0);
    const auto offsets = checked(near, {count, 3}), w = checked(weights, {count, 3});
    py::array_t<std::int64_t> indices({nz, ny, nx, Size(3)});
    py::array_t<bool> ambiguous({nz, ny, nx});
    auto out = indices.mutable_data();
    auto flag = ambiguous.mutable_data();
    {
        py::gil_scoped_release release;
        for (Size k = 0; k < nz; ++k) {
            const double Z = z[k];
            for (Size j = 0; j < ny; ++j) {
                const double Y = y[j];
                const Size row = (k * ny + j) * nx;
                double intercept[3], slope[3];
                for (int a = 0; a < 3; ++a) {
                    const auto Q = q + 9*a, G = g + 3*a;
                    intercept[a] = b[a] + Y*(G[1] + Q[4]*Y)
                                  + Z*(G[2] + Q[8]*Z + 2*Q[5]*Y) - (step[a]-1)*0.5;
                    slope[a] = G[0] + 2*(Q[1]*Y + Q[2]*Z);
                }
                for (Size i = 0; i < nx; ++i) {
                    const double X = x[i], r2 = X*X + Y*Y + Z*Z;
                    const double r3 = r2 * std::sqrt(r2);
                    double value[3];
                    for (int a = 0; a < 3; ++a)
                        value[a] = intercept[a] + X*(slope[a] + X*q[9*a]);
                    for (Size n = 0; n < count; ++n) {
                        const auto p = offsets + 3*n;
                        const double dx = X+p[0], dy = Y+p[1], dz = Z+p[2];
                        const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                        for (int a = 0; a < 3; ++a) value[a] -= w[3*n+a] * r;
                    }
                    bool uncertain = false;
                    for (int a = 0; a < 3; ++a) {
                        const double coord = value[a] / step[a];
                        const double v = std::floor(coord + 0.5);
                        const double margin = std::abs(coord-v) + (c[a]/step[a]*r3 + eps[a]);
                        // Route overflow, NaN and borderline cases to full evaluation.
                        const bool ok = v >= -0x1p63 && v < 0x1p63 && margin < 0.5;
                        uncertain |= !ok;
                        out[3*(row+i)+2-a] = ok ? static_cast<std::int64_t>(v) : 0;
                    }
                    flag[row+i] = uncertain;
                }
            }
        }
    }
    return py::make_tuple(indices, ambiguous);
}

} // namespace

PYBIND11_MODULE(_grid, m) {
    m.def("grid", &grid, "Evaluate a local 3D spline expansion, returning indices and a fallback mask.");
}
