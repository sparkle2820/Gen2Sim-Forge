| object | watertight | scale | frame | coacd | collision | mass | friction |
|---|---|||||||
| 003_cracker_box | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 005_tomato_soup_can | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 024_bowl | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |
| 025_mug | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |
| 037_scissors | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |

## FAIL details
- 024_bowl / coacd: fidelity could not be measured: containment test agrees with known answers only 0.532 of the time (floor 0.9); outward 1.000 inward 0.064. The source is too open for a winding-number inside-test, so over-coverage cannot be separated from under-coverage on it. -- this is 'not adjudicable', NOT 'the asset is bad'
- 025_mug / coacd: fidelity could not be measured: containment test agrees with known answers only 0.738 of the time (floor 0.9); outward 0.999 inward 0.476. The source is too open for a winding-number inside-test, so over-coverage cannot be separated from under-coverage on it. -- this is 'not adjudicable', NOT 'the asset is bad'
- 037_scissors / coacd: normalized symmetric Hausdorff 0.02691 > 0.0265 (the worst LIBERO candidate we accepted)
