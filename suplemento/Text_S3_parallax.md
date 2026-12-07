# Text S3. Parallax of the centroids

The homography of each camera maps the image to the litter plane, but the centroid of a bird's mask lies on its back, at a height *h* above the litter. With the lens at *H* = 202 cm above the litter, a point at height *h* and horizontal distance *r* from the point directly below the lens is imaged where a litter point at distance *r*·*H*/(*H* − *h*) would be. On the litter plane, every position measured at back height is therefore scaled about the point below the lens by the factor *k* = *H*/(*H* − *h*):

| Back height *h* (cm) | Scale factor *k* | Enlargement | Outward shift 70 cm from the center (cm) |
|---|---|---|---|
| 6 | 1.031 | +3.1% | 2.1 |
| 10 | 1.052 | +5.2% | 3.6 |
| 14 | 1.074 | +7.4% | 5.2 |
| 18 | 1.098 | +9.8% | 6.8 |

Back heights of about 6 cm in young chicks and 15–20 cm in standing birds at 40 d bracket the values in the table.

**Effect on the variables.** If neighboring birds have the same back height, the scaling is uniform. It enlarges the nearest-neighbor distance and the major axis in the same proportion, so it cancels in NND_BL. It does enlarge NND in centimeters, by 3–10%, increasingly with age. Within a date, the enlargement is the same for the three treatments, because birds of the same age were filmed at the same lens height.

**Height differences between neighbors.** When a lying bird (back at about 12 cm at 40 d) is next to a standing one (about 18 cm), their scale factors differ by 3.5%. Seventy centimeters from the center, this shifts their relative position by about 2.4 cm. In young chicks (6 vs. 9 cm), the shift is 1.6%, about 1.1 cm. In the corners of the litter, about 100 cm from the point below the lens, the 3.5% difference shifts relative positions by about 3.5 cm. These heights are assumed, not measured, and each bird is treated as a single point at its back height; the visible outline also includes parts of the body below the back, so the mask centroid lies somewhat below the back. The shifts are of the same order as the mean between-treatment differences in NND in centimeters (1.6 cm closer in cold and 0.9 cm farther apart in heat), which is one more reason why the centimeter-based variables are secondary. Because neighbors that lie at different heights bias both the distance and the axis, the effect on NND_BL is smaller, but its direction between treatments depends on posture, which was not scored.

Computed in `analise/revisao_r1.py`, section D.
