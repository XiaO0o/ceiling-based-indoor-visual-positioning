# Ceiling-based indoor visual positioning

Finds the place in a building from one phone photo of the ceiling.

Photos of the ceiling are matched with reference photos of known places. Quality-aware hierarchical fusion (QAHF)
combines the answers of four matching methods. The code is in `ceiling_localization/`.

SuperPoint and SuperGlue have a license of their own, so `ceiling_localization/models/` is not included.
