# Scientific Reports follow-up protocol, 16 December 2026 JST

Recorded before the new runs. These are post hoc corrections. The audit had
already compared the two checkpoint rules on the private recordings at
levels 0, 1 and 2 and rescaled the existing native speed errors by session.
Keep earlier outputs for comparison. Use the original subject splits and seed 0.

* FreeMan descriptors. Use the nominal 30 Hz subset rate for derivatives
  only. Keep the timestamp inputs to the network and the interpolation of
  predictions unchanged. Keep all references, eligibility rules, averaging
  within subjects, bootstrap intervals and nine-test Holm families. Expect
  1,941 primary cycles in 36 people, model speed error around 36.83 deg/s,
  with ROM and dimensionless jerk unchanged. No model retraining here.
* Private ablations. Score the six existing five-fold runs at levels 0,
  0.5, 1 and 2 using the minimum validation loss checkpoint for each fold,
  matching the full model. Also apply each fold to all five laboratory
  participants without fitting. Retain the 18 private paired tests at
  levels 0, 1 and 2, and participant intervals without tests in the lab.
  Expect smaller private effects, especially for long motion and phase.
  Laboratory transfer effects under this rule are unknown.
* Laboratory reference supervision. Start from the label-free recipe, set
  train_with_reference and the recovery target only. Keep the reliability
  head off. Train all five leave-one-participant-out folds for 50 epochs,
  score the final weights on 12 joints against both references and report
  the observed rank and participant results. Expect the primary mean to
  be within 1 mm of 16.7 mm. Use lab_v1_2_refsup_loso_seed0.
* Residual reporting. Distinguish errors on available joints from errors
  aligned and scored on common joint-frames. Use the existing matched
  control scores with their original averaging rule. No new fitting.
