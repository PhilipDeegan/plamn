#ifndef PLAMN_IONS_HPP
#define PLAMN_IONS_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/field/field_algorithm.hpp"
#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "dict.hpp"
#include "mkn/kul/for.hpp"
// #include "particle_initializers/particle_initializer_factory.hpp"

#include <cstddef>
#include <format>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace plamn
{
namespace core
{
    template<typename IonPopulation, typename Layout>
    class Ions
    {
    public:
        using value_type                = IonPopulation;
        using field_type                = IonPopulation::field_type;
        using vecfield_type             = IonPopulation::vecfield_type;
        using Float                     = field_type::type;
        using tensorfield_type          = IonPopulation::tensorfield_type;
        using particles_type            = IonPopulation::particles_type;
        using layout_type               = Layout;
        static constexpr auto dimension = Layout::dimension;


        Ions(Ions const&) = default;
        Ions(Ions&&)      = default;


        explicit Ions(plamn::initializer::Dict const& dict)
            : massDensity_{massDensityName(), HybridQuantity::Scalar::rho}
            , chargeDensity_{chargeDensityName(), HybridQuantity::Scalar::rho}
            , bulkVelocity_{"bulkVel", HybridQuantity::Vector::V}
            , populations_{mkn::kul::generate_from(
                  [&dict](auto ipop) { //
                      return IonPopulation{dict["pop" + std::to_string(ipop)]};
                  },
                  dict["nbrPopulations"].template to<std::size_t>())}
            , momentumTensor_{"momentumTensor", HybridQuantity::Tensor::M}
            , chargeFlux_{"chargeFlux", HybridQuantity::Vector::V}
            , chargeFluxE_{"chargeFluxE", HybridQuantity::Vector::E}
        {
        }


        MKN_KUL_FN_SIG_RET auto nbrPopulations() const { return populations_.size(); }
        MKN_KUL_FN_SIG_RET auto size() const { return nbrPopulations(); }

        MKN_KUL_FN_SIG_RET field_type const& massDensity() const { return massDensity_; }
        MKN_KUL_FN_SIG_RET field_type& massDensity() { return massDensity_; }

        MKN_KUL_FN_SIG_RET field_type const& chargeDensity() const { return chargeDensity_; }
        MKN_KUL_FN_SIG_RET field_type& chargeDensity() { return chargeDensity_; }

        MKN_KUL_FN_SIG_RET vecfield_type const& velocity() const { return bulkVelocity_; }
        MKN_KUL_FN_SIG_RET vecfield_type& velocity() { return bulkVelocity_; }

        MKN_KUL_FN_SIG_RET vecfield_type const& chargeFlux() const { return chargeFlux_; }
        MKN_KUL_FN_SIG_RET vecfield_type& chargeFlux() { return chargeFlux_; }

        // sum_s q_s fluxE_s: the ion current on the E nodes, Ohm's (layouts depositing fluxE)
        MKN_KUL_FN_SIG_RET vecfield_type const& chargeFluxE() const { return chargeFluxE_; }
        MKN_KUL_FN_SIG_RET vecfield_type& chargeFluxE() { return chargeFluxE_; }

        MKN_KUL_FN_SIG_RET std::string static chargeDensityName() { return "chargeDensity"; }
        MKN_KUL_FN_SIG_RET std::string static massDensityName() { return "massDensity"; }

        tensorfield_type const& momentumTensor() const { return momentumTensor_; }
        tensorfield_type& momentumTensor() { return momentumTensor_; }

        // drops the domain particles of all populations located in `boxes`
        void eraseDomainParticlesIn(auto const& boxes)
        {
            if (boxes.empty())
                return;

            for (auto& pop : populations_)
            {
                delete_particles_in(pop.domainParticles(), boxes);
                using Particles_t = std::decay_t<decltype(pop.domainParticles())>;
                if constexpr (is_chunked(Particles_t::layout_mode))
                    pop.domainParticles().template on_moved<ParticleType::Domain>();
            }
        }


        MKN_KUL_FN_SIG_RET auto begin() { return std::begin(populations_); }
        MKN_KUL_FN_SIG_RET auto end() { return std::end(populations_); }
        MKN_KUL_FN_SIG_RET auto begin() const { return std::begin(populations_); }
        MKN_KUL_FN_SIG_RET auto end() const { return std::end(populations_); }

        MKN_KUL_FN_SIG_RET auto& population(std::size_t const i)
        {
            if (i >= populations_.size())
                throw std::out_of_range("Ions population index out of range");
            return populations_[i];
        }

        MKN_KUL_FN_SIG_RET auto const& population(std::size_t const i) const
        {
            if (i >= populations_.size())
                throw std::out_of_range("Ions population index out of range");
            return populations_[i];
        }

        MKN_KUL_FN_SIG_RET bool isUsable() const
        {
            // not the momentum tensor: bound only when computed (plamn's computed quantities)
            auto usable = damn::core::isUsable(chargeDensity_, bulkVelocity_, massDensity_,
                                               chargeFlux_, chargeFluxE_);
            for (auto const& pop : populations_)
                usable &= usable and pop.isUsable();
            return usable;
        }



        MKN_KUL_FN_SIG_RET bool isSettable() const
        {
            auto settable = damn::core::isSettable(chargeDensity_, bulkVelocity_, momentumTensor_,
                                                   massDensity_, chargeFlux_, chargeFluxE_);
            for (auto const& pop : populations_)
                settable = settable and pop.isSettable();
            return settable;
        }



        //-------------------------------------------------------------------------
        //                  start the ResourcesUser interface
        //-------------------------------------------------------------------------



        MKN_KUL_FN_SIG_RET std::vector<IonPopulation>& getRunTimeResourcesViewList()
        {
            return populations_;
        }

        MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList()
        {
            return std::forward_as_tuple(bulkVelocity_, momentumTensor_, chargeDensity_,
                                         massDensity_, chargeFlux_, chargeFluxE_);
        }



        //-------------------------------------------------------------------------
        //                  ends the ResourcesUser interface
        //-------------------------------------------------------------------------


        MKN_KUL_FN_SIG_RET std::string to_str()
        {
            std::stringstream ss;
            ss << "Ions\n";
            ss << "------------------------------------\n";
            ss << "number of populations  : " << nbrPopulations() << "\n";
            for (auto& pop : populations_)
                ss << core::to_str(pop);
            return ss.str();
        }


        auto& operator[](std::size_t const i) const { return population(i); }
        auto& operator[](std::size_t const i) { return population(i); }

    private:
        field_type massDensity_;
        field_type chargeDensity_;
        vecfield_type bulkVelocity_;
        std::vector<IonPopulation> populations_;
        tensorfield_type momentumTensor_;
        vecfield_type chargeFlux_;
        vecfield_type chargeFluxE_;
    };

} // namespace core
} // namespace plamn



#endif
