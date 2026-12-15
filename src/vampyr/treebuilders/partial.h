#pragma once

#include <memory>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <MRCPP/treebuilders/partial_products.h>
#include <MRCPP/trees/FunctionTree.h>
#include <MRCPP/trees/MultiResolutionAnalysis.h>

namespace vampyr {

/// The 1D (dir) or 2D (the other two directions, ascending) part of a 3D MRA: same basis, root scale, boxes
template <int D> mrcpp::MultiResolutionAnalysis<D> sub_mra(const mrcpp::MultiResolutionAnalysis<3> &mra, const std::array<int, D> &dims) {
    const auto &b = mra.getWorldBox();
    std::array<int, D> l{}, nb{};
    std::array<double, D> sf{};
    for (int d = 0; d < D; d++) {
        l[d] = b.getCornerIndex().getTranslation(dims[d]);
        nb[d] = b.size(dims[d]);
        sf[d] = b.getScalingFactor(dims[d]);
    }
    mrcpp::BoundingBox<D> box(b.getScale(), l, nb, sf);
    return mrcpp::MultiResolutionAnalysis<D>(box, mra.getScalingBasis(), mra.getMaxDepth());
}

inline std::array<int, 2> plane_of(int dir) {
    if (dir < 0 or dir > 2) throw pybind11::value_error("dir must be 0, 1 or 2");
    return {dir == 0 ? 1 : 0, dir == 2 ? 1 : 2};
}

template <typename T> void bind_partial_products(pybind11::module &m) {
    namespace py = pybind11;
    using namespace mrcpp;
    using namespace pybind11::literals;

    m.def(
        "partial_dot",
        [](FunctionTree<2, T> &chi, FunctionTree<3, T> &phi, int dir) {
            plane_of(dir);
            auto out = std::make_unique<FunctionTree<1, T>>(sub_mra<1>(phi.getMRA(), {dir}));
            partial_dot<T>(*out, chi, phi, dir);
            return out;
        },
        "chi"_a,
        "phi"_a,
        "dir"_a = 2,
        R"mydelimiter(
        c(z) = int conj(chi(x, y)) phi(x, y, z) dx dy, exact in the multiwavelet basis.
        chi is a 2D tree on the plane MRA of phi (plane_mra(phi.MRA(), dir)), the result a
        1D tree on line_mra(phi.MRA(), dir). dir: the direction of the result (field axis).
        )mydelimiter");
    m.def(
        "partial_dot",
        [](std::vector<FunctionTree<2, T> *> chi, FunctionTree<3, T> &phi, int dir) {
            plane_of(dir);
            auto mra1 = sub_mra<1>(phi.getMRA(), {dir});
            std::vector<std::unique_ptr<FunctionTree<1, T>>> out;
            std::vector<FunctionTree<1, T> *> ptr;
            for (size_t i = 0; i < chi.size(); i++) {
                out.push_back(std::make_unique<FunctionTree<1, T>>(mra1));
                ptr.push_back(out.back().get());
            }
            partial_dot<T>(ptr, chi, phi, dir);
            return out;
        },
        "chi"_a,
        "phi"_a,
        "dir"_a = 2,
        "Batched partial_dot: one 1D tree per chi; phi is read once.");
    m.def(
        "outer",
        [](FunctionTree<1, T> &c, FunctionTree<2, T> &chi, const MultiResolutionAnalysis<3> &mra, double prec, int dir, bool abs_prec) {
            plane_of(dir);
            auto out = std::make_unique<FunctionTree<3, T>>(mra);
            outer<T>(prec, *out, c, chi, dir, -1, abs_prec);
            return out;
        },
        "c"_a,
        "chi"_a,
        "mra"_a,
        "prec"_a,
        "dir"_a = 2,
        "abs_prec"_a = false,
        "c(z) chi(x, y) as a 3D tree on mra, grid adapted to prec (tensor products of node coefficients).");
    m.def(
        "outer_sum",
        [](const std::vector<T> &coefs,
           std::vector<FunctionTree<1, T> *> c,
           std::vector<FunctionTree<2, T> *> chi,
           const MultiResolutionAnalysis<3> &mra,
           double prec,
           int dir,
           bool abs_prec) {
            plane_of(dir);
            if (coefs.size() != c.size() or c.size() != chi.size()) throw py::value_error("coefs, c and chi differ in length");
            auto out = std::make_unique<FunctionTree<3, T>>(mra);
            outer_sum<T>(prec, *out, coefs, c, chi, dir, -1, abs_prec);
            return out;
        },
        "coefs"_a,
        "c"_a,
        "chi"_a,
        "mra"_a,
        "prec"_a,
        "dir"_a = 2,
        "abs_prec"_a = false,
        "sum_m coefs[m] c_m(z) chi_m(x, y) as one 3D tree, built once (no tree per term).");
    m.def(
        "add_outer",
        [](FunctionTree<3, T> &out, T coef, FunctionTree<1, T> &c, FunctionTree<2, T> &chi, double prec, int dir, bool abs_prec) {
            plane_of(dir);
            add_outer<T>(prec, out, coef, c, chi, dir, -1, abs_prec);
        },
        "out"_a,
        "coef"_a,
        "c"_a,
        "chi"_a,
        "prec"_a,
        "dir"_a = 2,
        "abs_prec"_a = false,
        "out <- out + coef c(z) chi(x, y), in place.");
}

inline void partial_products(pybind11::module &m) {
    namespace py = pybind11;
    using namespace pybind11::literals;
    m.def(
        "line_mra",
        [](const mrcpp::MultiResolutionAnalysis<3> &mra, int dir) {
            plane_of(dir);
            return sub_mra<1>(mra, {dir});
        },
        "mra"_a,
        "dir"_a = 2,
        "The 1D MRA of direction dir of a 3D MRA (result MRA of partial_dot).");
    m.def(
        "plane_mra",
        [](const mrcpp::MultiResolutionAnalysis<3> &mra, int dir) { return sub_mra<2>(mra, plane_of(dir)); },
        "mra"_a,
        "dir"_a = 2,
        "The 2D MRA of the two directions other than dir (ascending) of a 3D MRA.");
    bind_partial_products<double>(m);
    bind_partial_products<ComplexDouble>(m);
}

} // namespace vampyr
