# Corrected CBO-DIQKD code

The function g_q_alpha uses the corrected/explicit term:

    overlap_sq = (s ** 2) / 4.0 - (abs(alpha) ** 2)

This is the Python form of s^2/4 - alpha^2 in Eq. (23)/(27) of Woodhead-Acin-Pironio.

Validation values:
{
  "g_0_0p9_at_2": 0.1417641246984841,
  "gbar_0_0p9_at_2": 0.0,
  "s_star_0_0p9": 2.4633794639603726,
  "Q_0p9": 2.6907248094147422,
  "gbar_0_0p9_at_Q": 1.0,
  "chsh_alpha1_S2sqrt2": 1.0,
  "all_checks_passed": true
}

Generated figures:
- fig1_cbo_alpha_opt.png/pdf
- fig2_cbo_multi_param.png/pdf
- fig3_rate_curves.png/pdf
- fig4_alpha_comparison.png/pdf
- fig5_entropy_bo_advantage.png/pdf
- cbo_diqkd_corrected_report.pdf

Important: finite_key_proxy is not an EAT-certified finite-key function. Replace it with EAT_KeyLength before claiming finite-key certified security.
