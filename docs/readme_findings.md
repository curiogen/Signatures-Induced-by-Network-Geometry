Each network in an ensemble is described by {p} structural observables. The eigenvalue spectrum of their
correlation matrix across the ensemble ({M} networks or subsamples) measures how many independent directions of
variation the ensemble has. The numbers below are generated from the saved results by `1.3 Validation/summary_numbers.py`.

1. **Network observables vary together.** The leading mode carries {hyperbolic_range} of the variance in hyperbolic
   ensembles, {waxman_range} in Waxman ensembles and {emp_range} in subsamples of three real networks, against
   {shuffle_q95} for independent observables.
2. **Spectral concentration is not a unique signature of geometry.** Erdős–Rényi and degree-preserving versions of
   the same networks are as concentrated or more ({synthetic_null_range} for the synthetic models; at least one
   randomized version is as concentrated or more in {n_null_ge} of {n_config} configurations).
3. **The correlation structure carries information that concentration does not.** At the reference parameters the
   hyperbolic correlation matrix differs from those of its Erdős–Rényi and degree-preserving versions (RMS difference
   of off-diagonal correlations {d_hyp_er} and {d_hyp_dp}) more than two independent hyperbolic ensembles differ
   ({d_hyp_self}); {hyp_separation}. For the Waxman model the distributions overlap ({d_wax_er} and {d_wax_dp} vs. {d_wax_self}),
   so the difference is specific to the hyperbolic model tested and not a demonstrated property of geometry in general.
4. **Redundancy and ensemble size shape apparent dimensionality.** Ensembles of 30 networks overestimate the
   leading-mode share by about {hyp_inflation_M30} %; removing near-duplicate observables lowers Twitch from {twitch}
   to {red_twitch_l1}. The hyperbolic leading mode shifts clearly
   for {hyperbolic_clear_names}; shifts for {hyperbolic_marginal_names} (hyperbolic) and {waxman_marginal_names} (Waxman) are marginal.
5. **Empirical signatures are not reproduced by the tested models.** Real networks differ from their randomized
   versions and have leading modes unlike those of the models; for e-mail and Twitch the degree sequence largely fixes
   the leading mode (|cos| {cos_email_dp} and {cos_twitch_dp}).
