/*!
 @file libri_hermitian_cs.h
 @brief LibRI contractions with complex Hermitian LRI coefficients
        C^P_{ba} = conj(C^P_{ab}) (e.g. the Q4C spinor-AO basis).

 LibRI stores one tile Cs[I][{J,R}](P, a, b) per atom pair with the ABF P and the first
 AO index a on atom I. The LRI expansion of a pair density needs both orientations,
   rho_{ab} = sum_{P on atom(a)} C^P_{ab} P + sum_{P on atom(b)} C^P_{ab} P ,
 and LibRI realises the second orientation by reading the same tile with the AO indices
 exchanged, which is exact only for a symmetric real coefficient. For a Hermitian complex
 coefficient the exchanged tile is the conjugate tile. The helpers below register the
 conjugate tiles as a second LibRI dataset ("Cs_conj") and run every orientation term as a
 separate cal_loop3 call with the correct (natural / conjugate) dataset on each side.

 The assignment of the terms follows from the index structure of the LibRI labels
 (see the comments in each helper).
 */
#ifndef LIBRI_HERMITIAN_CS_H
#define LIBRI_HERMITIAN_CS_H

#ifdef LIBRPA_USE_LIBRI

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <RI/physics/Exx.h>
#include <RI/physics/GW.h>
#include <RI/physics/RPA.h>
#include <RI/ri/Label.h>

namespace librpa_int
{

//! Name of the conjugate coefficient dataset inside a LibRI LRI object
inline std::string libri_cs_conj_dataset_name()
{
    return "Cs_conj";
}

//! Name of the natural coefficient dataset set by RPA/GW/Exx::set_Cs with an empty suffix
inline std::string libri_cs_natural_dataset_name()
{
    return "Cs_";
}

//! Register the conjugate coefficient tiles as the dataset "Cs_conj" of a LibRI LRI object.
//! The natural tiles must have been set before with set_Cs (dataset "Cs_").
template <typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void libri_register_conjugate_cs(
    RI::LRI<TA, Tcell, Ndim, Tdata> &lri,
    const std::map<TA, std::map<std::pair<TA, std::array<Tcell, Ndim>>, RI::Tensor<Tdata>>> &cs_conj,
    const double threshold)
{
    lri.set_tensors_map2(cs_conj, {RI::Label::ab::a, RI::Label::ab::b},
                         {{"threshold_filter", threshold}}, libri_cs_conj_dataset_name());
}

//! chi0_PQ(tau) = - sum_{abcd} C^P_{da} C^Q_{bc} G_{ab}(tau) G_{cd}(-tau)
//!
//! LibRI: C_a(a0=P; a1, a2), C_b(b0=Q; b1, b2); Gs_pos = G(tau), Gs_neg = G(-tau)^T
//! (the LibRPA caller stores conj(G(-tau)) in Gs_neg, which is G(-tau)^T for a
//! Hermitian G(k)). The four orientation terms are
//!   C_a natural (d on P atom), C_b natural (b on Q atom): a2b1 = G(tau), a1b2 = G(-tau)^T
//!   C_a conj    (a on P atom), C_b natural               : a1b1 = G(tau), a2b2 = G(-tau)^T
//!   C_a natural,               C_b conj (c on Q atom)    : a2b2 = G(tau), a1b1 = G(-tau)^T
//!   C_a conj,                  C_b conj                  : a1b2 = G(tau), a2b1 = G(-tau)^T
template <typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void libri_cal_chi0s_hermitian_cs(RI::RPA<TA, Tcell, Ndim, Tdata> &rpa)
{
    namespace Label = RI::Label;
    auto &lri = rpa.lri;
    const std::string cs_natural = libri_cs_natural_dataset_name();
    const std::string cs_conj = libri_cs_conj_dataset_name();
    const std::string gs_pos = "Gs_pos_";
    const std::string gs_neg = "Gs_neg_";

    rpa.chi0s.clear();

    // a1*, a2* labels attached to Gs_pos / Gs_neg as in the first RPA::cal_chi0s call
    lri.data_ab_name[Label::ab::a1b1] = gs_pos;
    lri.data_ab_name[Label::ab::a1b2] = gs_pos;
    lri.data_ab_name[Label::ab::a2b1] = gs_neg;
    lri.data_ab_name[Label::ab::a2b2] = gs_neg;
    // term (conj, conj): a1b2 = G(tau), a2b1 = G(-tau)^T
    lri.data_ab_name[Label::ab::a] = cs_conj;
    lri.data_ab_name[Label::ab::b] = cs_conj;
    lri.cal_loop3({Label::ab_ab::a1b2_a2b1}, rpa.chi0s);
    // term (conj, natural): a1b1 = G(tau), a2b2 = G(-tau)^T
    lri.data_ab_name[Label::ab::a] = cs_conj;
    lri.data_ab_name[Label::ab::b] = cs_natural;
    lri.cal_loop3({Label::ab_ab::a1b1_a2b2}, rpa.chi0s);

    // a1*, a2* labels swapped as in the second RPA::cal_chi0s call
    lri.data_ab_name[Label::ab::a1b1] = gs_neg;
    lri.data_ab_name[Label::ab::a1b2] = gs_neg;
    lri.data_ab_name[Label::ab::a2b1] = gs_pos;
    lri.data_ab_name[Label::ab::a2b2] = gs_pos;
    // term (natural, conj): a2b2 = G(tau), a1b1 = G(-tau)^T
    lri.data_ab_name[Label::ab::a] = cs_natural;
    lri.data_ab_name[Label::ab::b] = cs_conj;
    lri.cal_loop3({Label::ab_ab::a1b1_a2b2}, rpa.chi0s);
    // term (natural, natural): a2b1 = G(tau), a1b2 = G(-tau)^T
    lri.data_ab_name[Label::ab::a] = cs_natural;
    lri.data_ab_name[Label::ab::b] = cs_natural;
    lri.cal_loop3({Label::ab_ab::a1b2_a2b1}, rpa.chi0s);
}

//! Shared driver of the GW self-energy and the exchange Hamiltonian:
//!   X_ab = sum_{cd} sum_{PQ} C^P_{ac} K_{PQ} M_{cd} C^Q_{db}
//! with K = W (a0b0) or V, and M = G or the density matrix on the a?b? label.
//! Orientation terms (result indices always (a, b) in natural order):
//!   C_a natural (a on P atom), C_b natural (d on Q atom): M on a2b1
//!   C_a conj    (c on P atom), C_b natural               : M on a1b1
//!   C_a natural,               C_b conj (b on Q atom)    : M on a2b2
//!   C_a conj,                  C_b conj                  : M on a1b2
template <typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void libri_cal_kernel_mid_hermitian_cs(
    RI::LRI<TA, Tcell, Ndim, Tdata> &lri,
    const std::string &kernel_dataset_name,
    const std::string &middle_dataset_name,
    std::map<TA, std::map<std::pair<TA, std::array<Tcell, Ndim>>, RI::Tensor<Tdata>>> &result)
{
    namespace Label = RI::Label;
    const std::string cs_natural = libri_cs_natural_dataset_name();
    const std::string cs_conj = libri_cs_conj_dataset_name();

    lri.data_ab_name[Label::ab::a0b0] = kernel_dataset_name;
    lri.data_ab_name[Label::ab::a1b1] = middle_dataset_name;
    lri.data_ab_name[Label::ab::a1b2] = middle_dataset_name;
    lri.data_ab_name[Label::ab::a2b1] = middle_dataset_name;
    lri.data_ab_name[Label::ab::a2b2] = middle_dataset_name;

    // term (natural, natural): M on a2b1
    lri.data_ab_name[Label::ab::a] = cs_natural;
    lri.data_ab_name[Label::ab::b] = cs_natural;
    lri.cal_loop3({Label::ab_ab::a0b0_a2b1}, result);
    // term (conj, natural): M on a1b1
    lri.data_ab_name[Label::ab::a] = cs_conj;
    lri.data_ab_name[Label::ab::b] = cs_natural;
    lri.cal_loop3({Label::ab_ab::a0b0_a1b1}, result);
    // term (natural, conj): M on a2b2
    lri.data_ab_name[Label::ab::a] = cs_natural;
    lri.data_ab_name[Label::ab::b] = cs_conj;
    lri.cal_loop3({Label::ab_ab::a0b0_a2b2}, result);
    // term (conj, conj): M on a1b2
    lri.data_ab_name[Label::ab::a] = cs_conj;
    lri.data_ab_name[Label::ab::b] = cs_conj;
    lri.cal_loop3({Label::ab_ab::a0b0_a1b2}, result);
}

//! Sigma_ab(tau) = - sum C^P_{ac} W_PQ(tau) G_cd(tau) C^Q_{db}, Hermitian coefficients.
//! Replaces GW::cal_Sigmas() (datasets "Ws_", "Gs_" set by set_Ws / set_Gs).
template <typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void libri_cal_Sigmas_hermitian_cs(RI::GW<TA, Tcell, Ndim, Tdata> &gw)
{
    gw.Sigmas.clear();
    libri_cal_kernel_mid_hermitian_cs(gw.lri, "Ws_", "Gs_", gw.Sigmas);
}

//! H^x_ab = - sum C^P_{ac} V_PQ D_cd C^Q_{db}, Hermitian coefficients.
//! Replaces Exx::cal_Hs() (datasets "Vs_", "Ds_" set by set_Vs / set_Ds).
template <typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void libri_cal_Hs_hermitian_cs(RI::Exx<TA, Tcell, Ndim, Tdata> &exx)
{
    exx.Hs.clear();
    libri_cal_kernel_mid_hermitian_cs(exx.lri, "Vs_", "Ds_", exx.Hs);
}

} // namespace librpa_int

#endif // LIBRPA_USE_LIBRI

#endif // LIBRI_HERMITIAN_CS_H
