# Pointwise error review

Each sampled error receives one label using the saved predicted weights, listed weights, and volume-rule outcomes. Image links are provided for follow-up inspection.

## Pointwise — 30 sampled errors (seed 42)

- `test-00169` [A](images/test-00169-A.png) · [B](images/test-00169-B.png) — gold A (0.3/0.23 lb), predicted B (0.310/0.350 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.3/0.23 lb; predicted A/B weights are 0.31/0.35 lb. The listed heavier object is only 1.30x as heavy, and the predicted ordering is reversed.
- `test-00028` [A](images/test-00028-A.png) · [B](images/test-00028-B.png) — gold A (2.3/1.75 lb), predicted B (1.500/1.600 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 2.3/1.75 lb; predicted A/B weights are 1.5/1.6 lb. The listed heavier object is only 1.31x as heavy, and the predicted ordering is reversed.
- `test-00412` [A](images/test-00412-A.png) · [B](images/test-00412-B.png) — gold A (2.25/1.6 lb), predicted B (2.300/2.700 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 2.25/1.6 lb; predicted A/B weights are 2.3/2.7 lb. The listed heavier object is only 1.41x as heavy, and the predicted ordering is reversed.
- `test-00393` [A](images/test-00393-A.png) · [B](images/test-00393-B.png) — gold A (9/2.2 lb), predicted B (2.200/2.650 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 9/2.2 lb; predicted A/B weights are 2.2/2.65 lb. The heavier object (A) is underestimated by 6.8 lb, the larger contribution to the reversal.
- `test-00353` [A](images/test-00353-A.png) · [B](images/test-00353-B.png) — gold A (1.75/0.89 lb), predicted B (0.650/1.100 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 1.75/0.89 lb; predicted A/B weights are 0.65/1.1 lb. The heavier object (A) is underestimated by 1.1 lb, the larger contribution to the reversal.
- `test-00210` [A](images/test-00210-A.png) · [B](images/test-00210-B.png) — gold A (0.33/0.2 lb), predicted B (0.250/0.450 lb).
  - Category: Dominant overestimate
  - Evidence: Listed A/B weights are 0.33/0.2 lb; predicted A/B weights are 0.25/0.45 lb. The lighter object (B) is overestimated by 0.25 lb, the larger contribution to the reversal.
- `test-00166` [A](images/test-00166-A.png) · [B](images/test-00166-B.png) — gold B (0.29/0.49 lb), predicted A (0.500/0.440 lb).
  - Category: Dominant overestimate
  - Evidence: Listed A/B weights are 0.29/0.49 lb; predicted A/B weights are 0.5/0.44 lb. The lighter object (A) is overestimated by 0.21 lb, the larger contribution to the reversal.
- `test-00859` [A](images/test-00859-A.png) · [B](images/test-00859-B.png) — gold A (1.59/0.5 lb), predicted B (0.450/0.800 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 1.59/0.5 lb; predicted A/B weights are 0.45/0.8 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00135` [A](images/test-00135-A.png) · [B](images/test-00135-B.png) — gold B (1.73/2.5 lb), predicted A (4.500/1.600 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 1.73/2.5 lb; predicted A/B weights are 4.5/1.6 lb. The listed heavier object is only 1.45x as heavy, and the predicted ordering is reversed.
- `test-00657` [A](images/test-00657-A.png) · [B](images/test-00657-B.png) — gold A (0.35/0.18 lb), predicted B (0.110/0.400 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.35/0.18 lb; predicted A/B weights are 0.11/0.4 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00035` [A](images/test-00035-A.png) · [B](images/test-00035-B.png) — gold A (0.95/0.41 lb), predicted B (0.550/0.600 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.95/0.41 lb; predicted A/B weights are 0.55/0.6 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00983` [A](images/test-00983-A.png) · [B](images/test-00983-B.png) — gold B (0.72/1.51 lb), predicted A (0.600/0.500 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.72/1.51 lb; predicted A/B weights are 0.6/0.5 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00886` [A](images/test-00886-A.png) · [B](images/test-00886-B.png) — gold A (0.77/0.59 lb), predicted B (0.400/0.550 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.77/0.59 lb; predicted A/B weights are 0.4/0.55 lb. The listed heavier object is only 1.31x as heavy, and the predicted ordering is reversed.
- `test-00323` [A](images/test-00323-A.png) · [B](images/test-00323-B.png) — gold B (0.9/1.98 lb), predicted A (1.300/1.100 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 0.9/1.98 lb; predicted A/B weights are 1.3/1.1 lb. The heavier object (B) is underestimated by 0.88 lb, the larger contribution to the reversal.
- `test-00354` [A](images/test-00354-A.png) · [B](images/test-00354-B.png) — gold B (1.6/2.45 lb), predicted A (2.700/2.200 lb).
  - Category: Dominant overestimate
  - Evidence: Listed A/B weights are 1.6/2.45 lb; predicted A/B weights are 2.7/2.2 lb. The lighter object (A) is overestimated by 1.1 lb, the larger contribution to the reversal.
- `test-00819` [A](images/test-00819-A.png) · [B](images/test-00819-B.png) — gold A (2.2/1.2 lb), predicted B (2.400/2.500 lb).
  - Category: Dominant overestimate
  - Evidence: Listed A/B weights are 2.2/1.2 lb; predicted A/B weights are 2.4/2.5 lb. The lighter object (B) is overestimated by 1.3 lb, the larger contribution to the reversal.
- `test-00976` [A](images/test-00976-A.png) · [B](images/test-00976-B.png) — gold A (0.22/0.04 lb), predicted B (0.220/0.220 lb).
  - Category: Exact tie
  - Evidence: Listed A/B weights are 0.22/0.04 lb; predicted A/B weights are 0.22/0.22 lb. The equal predictions select B under the tie rule.
- `test-00148` [A](images/test-00148-A.png) · [B](images/test-00148-B.png) — gold B (0.55/1.09 lb), predicted A (0.260/0.180 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 0.55/1.09 lb; predicted A/B weights are 0.26/0.18 lb. The heavier object (B) is underestimated by 0.91 lb, the larger contribution to the reversal.
- `test-00513` [A](images/test-00513-A.png) · [B](images/test-00513-B.png) — gold A (0.81/0.5 lb), predicted B (0.750/0.900 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.81/0.5 lb; predicted A/B weights are 0.75/0.9 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00455` [A](images/test-00455-A.png) · [B](images/test-00455-B.png) — gold B (0.4/0.5 lb), predicted A (0.500/0.450 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.4/0.5 lb; predicted A/B weights are 0.5/0.45 lb. The listed heavier object is only 1.25x as heavy, and the predicted ordering is reversed.
- `test-00504` [A](images/test-00504-A.png) · [B](images/test-00504-B.png) — gold A (11/0.55 lb), predicted B (0.650/0.800 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 11/0.55 lb; predicted A/B weights are 0.65/0.8 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00410` [A](images/test-00410-A.png) · [B](images/test-00410-B.png) — gold A (1.15/0.35 lb), predicted B (0.650/0.650 lb).
  - Category: Exact tie
  - Evidence: Listed A/B weights are 1.15/0.35 lb; predicted A/B weights are 0.65/0.65 lb. The equal predictions select B under the tie rule.
- `test-00320` [A](images/test-00320-A.png) · [B](images/test-00320-B.png) — gold B (1.08/1.41 lb), predicted A (1.100/0.650 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 1.08/1.41 lb; predicted A/B weights are 1.1/0.65 lb. The listed heavier object is only 1.31x as heavy, and the predicted ordering is reversed.
- `test-00988` [A](images/test-00988-A.png) · [B](images/test-00988-B.png) — gold A (8/3.1 lb), predicted B (1.300/2.130 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 8/3.1 lb; predicted A/B weights are 1.3/2.13 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00929` [A](images/test-00929-A.png) · [B](images/test-00929-B.png) — gold B (0.6/0.85 lb), predicted A (0.450/0.440 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.6/0.85 lb; predicted A/B weights are 0.45/0.44 lb. The listed heavier object is only 1.42x as heavy, and the predicted ordering is reversed.
- `test-00427` [A](images/test-00427-A.png) · [B](images/test-00427-B.png) — gold A (0.66/0.5 lb), predicted B (0.730/0.750 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.66/0.5 lb; predicted A/B weights are 0.73/0.75 lb. The listed heavier object is only 1.32x as heavy, and the predicted ordering is reversed.
- `test-00914` [A](images/test-00914-A.png) · [B](images/test-00914-B.png) — gold B (0.25/0.35 lb), predicted A (0.280/0.250 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.25/0.35 lb; predicted A/B weights are 0.28/0.25 lb. The listed heavier object is only 1.40x as heavy, and the predicted ordering is reversed.
- `test-00635` [A](images/test-00635-A.png) · [B](images/test-00635-B.png) — gold B (0.3/0.5 lb), predicted A (0.440/0.040 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.3/0.5 lb; predicted A/B weights are 0.44/0.04 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00006` [A](images/test-00006-A.png) · [B](images/test-00006-B.png) — gold A (0.25/0.18 lb), predicted B (0.130/0.200 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.25/0.18 lb; predicted A/B weights are 0.13/0.2 lb. The listed heavier object is only 1.39x as heavy, and the predicted ordering is reversed.
- `test-00601` [A](images/test-00601-A.png) · [B](images/test-00601-B.png) — gold A (7/2.88 lb), predicted B (2.400/2.500 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 7/2.88 lb; predicted A/B weights are 2.4/2.5 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.

## Pointwise LoRA — 30 sampled errors (seed 42)

- `test-00766` [A](images/test-00766-A.png) · [B](images/test-00766-B.png) — gold B (3.3/4.41 lb), predicted A (5.199/3.601 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 3.3/4.41 lb; predicted A/B weights are 5.1989/3.6011 lb. The listed heavier object is only 1.34x as heavy, and the predicted ordering is reversed.
- `test-00131` [A](images/test-00131-A.png) · [B](images/test-00131-B.png) — gold B (0.49/1.1 lb), predicted A (0.794/0.622 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.49/1.1 lb; predicted A/B weights are 0.7942/0.6221 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00049` [A](images/test-00049-A.png) · [B](images/test-00049-B.png) — gold B (0.4/0.81 lb), predicted A (0.706/0.595 lb).
  - Category: Two-sided error
  - Evidence: Listed A/B weights are 0.4/0.81 lb; predicted A/B weights are 0.7063/0.5948 lb. The heavier object (B) is underestimated by 0.2152 lb and the lighter object (A) is overestimated by 0.3063 lb.
- `test-00877` [A](images/test-00877-A.png) · [B](images/test-00877-B.png) — gold A (2.2/0.42 lb), predicted B (0.523/0.628 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 2.2/0.42 lb; predicted A/B weights are 0.5229/0.6282 lb. The heavier object (A) is underestimated by 1.6771 lb, the larger contribution to the reversal.
- `test-00291` [A](images/test-00291-A.png) · [B](images/test-00291-B.png) — gold B (0.47/0.66 lb), predicted A (0.440/0.389 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.47/0.66 lb; predicted A/B weights are 0.4403/0.3886 lb. The listed heavier object is only 1.40x as heavy, and the predicted ordering is reversed.
- `test-00263` [A](images/test-00263-A.png) · [B](images/test-00263-B.png) — gold B (0.81/1.1 lb), predicted A (1.260/0.525 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.81/1.1 lb; predicted A/B weights are 1.2604/0.5249 lb. The listed heavier object is only 1.36x as heavy, and the predicted ordering is reversed.
- `test-00228` [A](images/test-00228-A.png) · [B](images/test-00228-B.png) — gold A (0.25/0.11 lb), predicted B (0.140/0.147 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.25/0.11 lb; predicted A/B weights are 0.1396/0.1475 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00167` [A](images/test-00167-A.png) · [B](images/test-00167-B.png) — gold B (0.26/0.5 lb), predicted A (0.550/0.390 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.26/0.5 lb; predicted A/B weights are 0.5501/0.3901 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00938` [A](images/test-00938-A.png) · [B](images/test-00938-B.png) — gold A (0.63/0.3 lb), predicted B (0.317/0.456 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.63/0.3 lb; predicted A/B weights are 0.3171/0.456 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00122` [A](images/test-00122-A.png) · [B](images/test-00122-B.png) — gold A (3.2/1.1 lb), predicted B (1.307/1.905 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 3.2/1.1 lb; predicted A/B weights are 1.3068/1.9051 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00815` [A](images/test-00815-A.png) · [B](images/test-00815-B.png) — gold A (1.54/0.88 lb), predicted B (1.224/3.104 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 1.54/0.88 lb; predicted A/B weights are 1.224/3.1044 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00635` [A](images/test-00635-A.png) · [B](images/test-00635-B.png) — gold B (0.3/0.5 lb), predicted A (0.495/0.346 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.3/0.5 lb; predicted A/B weights are 0.495/0.3456 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00120` [A](images/test-00120-A.png) · [B](images/test-00120-B.png) — gold B (3.45/11.65 lb), predicted A (7.106/5.078 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 3.45/11.65 lb; predicted A/B weights are 7.106/5.0784 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00686` [A](images/test-00686-A.png) · [B](images/test-00686-B.png) — gold A (0.3/0.2 lb), predicted B (0.320/0.583 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.3/0.2 lb; predicted A/B weights are 0.3196/0.5833 lb. The listed heavier object is only 1.50x as heavy, and the predicted ordering is reversed.
- `test-00456` [A](images/test-00456-A.png) · [B](images/test-00456-B.png) — gold B (0.15/0.88 lb), predicted A (0.384/0.236 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.15/0.88 lb; predicted A/B weights are 0.384/0.2357 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00063` [A](images/test-00063-A.png) · [B](images/test-00063-B.png) — gold A (3.96/3 lb), predicted B (4.447/5.158 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 3.96/3 lb; predicted A/B weights are 4.4468/5.1584 lb. The listed heavier object is only 1.32x as heavy, and the predicted ordering is reversed.
- `test-00975` [A](images/test-00975-A.png) · [B](images/test-00975-B.png) — gold B (1.54/5 lb), predicted A (1.935/1.890 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 1.54/5 lb; predicted A/B weights are 1.9351/1.8903 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00862` [A](images/test-00862-A.png) · [B](images/test-00862-B.png) — gold B (2.1/2.8 lb), predicted A (2.676/2.666 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 2.1/2.8 lb; predicted A/B weights are 2.6761/2.6657 lb. The listed heavier object is only 1.33x as heavy, and the predicted ordering is reversed.
- `test-00225` [A](images/test-00225-A.png) · [B](images/test-00225-B.png) — gold B (5.8/11 lb), predicted A (4.243/3.894 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 5.8/11 lb; predicted A/B weights are 4.2432/3.8938 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00250` [A](images/test-00250-A.png) · [B](images/test-00250-B.png) — gold B (0.26/0.65 lb), predicted A (0.525/0.501 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.26/0.65 lb; predicted A/B weights are 0.5249/0.5009 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00546` [A](images/test-00546-A.png) · [B](images/test-00546-B.png) — gold B (5.8/12 lb), predicted A (11.092/5.665 lb).
  - Category: Two-sided error
  - Evidence: Listed A/B weights are 5.8/12 lb; predicted A/B weights are 11.0923/5.6654 lb. The heavier object (B) is underestimated by 6.3346 lb and the lighter object (A) is overestimated by 5.2923 lb.
- `test-00702` [A](images/test-00702-A.png) · [B](images/test-00702-B.png) — gold B (0.33/0.56 lb), predicted A (0.740/0.485 lb).
  - Category: Dominant overestimate
  - Evidence: Listed A/B weights are 0.33/0.56 lb; predicted A/B weights are 0.7402/0.4855 lb. The lighter object (A) is overestimated by 0.4102 lb, the larger contribution to the reversal.
- `test-00846` [A](images/test-00846-A.png) · [B](images/test-00846-B.png) — gold B (0.81/1.8 lb), predicted A (1.464/0.531 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.81/1.8 lb; predicted A/B weights are 1.4635/0.5311 lb. The prediction selects A, the same incorrect choice as the bounding-box volume rule.
- `test-00657` [A](images/test-00657-A.png) · [B](images/test-00657-B.png) — gold A (0.35/0.18 lb), predicted B (0.118/0.559 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.35/0.18 lb; predicted A/B weights are 0.1176/0.5588 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00223` [A](images/test-00223-A.png) · [B](images/test-00223-B.png) — gold B (0.62/1.1 lb), predicted A (0.704/0.648 lb).
  - Category: Dominant underestimate
  - Evidence: Listed A/B weights are 0.62/1.1 lb; predicted A/B weights are 0.7036/0.6482 lb. The heavier object (B) is underestimated by 0.4518 lb, the larger contribution to the reversal.
- `test-00874` [A](images/test-00874-A.png) · [B](images/test-00874-B.png) — gold B (0.5/0.65 lb), predicted A (0.636/0.565 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.5/0.65 lb; predicted A/B weights are 0.6356/0.5653 lb. The listed heavier object is only 1.30x as heavy, and the predicted ordering is reversed.
- `test-00455` [A](images/test-00455-A.png) · [B](images/test-00455-B.png) — gold B (0.4/0.5 lb), predicted A (0.755/0.656 lb).
  - Category: Close-weight reversal
  - Evidence: Listed A/B weights are 0.4/0.5 lb; predicted A/B weights are 0.7548/0.6558 lb. The listed heavier object is only 1.25x as heavy, and the predicted ordering is reversed.
- `test-00905` [A](images/test-00905-A.png) · [B](images/test-00905-B.png) — gold A (5/2 lb), predicted B (1.890/4.113 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 5/2 lb; predicted A/B weights are 1.8903/4.1126 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00493` [A](images/test-00493-A.png) · [B](images/test-00493-B.png) — gold A (0.44/0.09 lb), predicted B (0.474/1.112 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 0.44/0.09 lb; predicted A/B weights are 0.4742/1.1123 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.
- `test-00859` [A](images/test-00859-A.png) · [B](images/test-00859-B.png) — gold A (1.59/0.5 lb), predicted B (0.346/0.771 lb).
  - Category: Volume-rule agreement
  - Evidence: Listed A/B weights are 1.59/0.5 lb; predicted A/B weights are 0.3456/0.7712 lb. The prediction selects B, the same incorrect choice as the bounding-box volume rule.

## Category counts

Each column summarizes 30 sampled failures (seed 42).

| Category | GPT Pointwise | Pointwise LoRA |
|---|---:|---:|
| Exact tie | 2/30 | 0/30 |
| Close-weight reversal | 11/30 | 8/30 |
| Volume-rule agreement | 9/30 | 17/30 |
| Dominant underestimate | 4/30 | 2/30 |
| Dominant overestimate | 4/30 | 1/30 |
| Two-sided error | 0/30 | 2/30 |

Classification priority: exact predicted tie, listed weight ratio below 1.5, agreement with the incorrect volume-rule choice, then direction of weight error. In the last group, an estimate error is dominant when it contributes more than twice as many pounds toward the reversal as the other object's error; otherwise, the reversal is labeled two-sided. These labels describe observable outcomes and do not identify internal model reasoning or visual causes.

