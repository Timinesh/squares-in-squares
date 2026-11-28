# Squares in Squares: packing n unit squares in the smallest square

## Files
- `build_seed.py` builds `submission.csv` for all 1000 puzzles from known constructions (Goebel strip, tilted block, off-center block, L-extension, truncation). Plain grid elsewhere.
- `search.py` parallel search that tries to improve small puzzles (n up to 100) and carries gains to larger n.

## Build the seed file
```
python3 build_seed.py
```
Writes `submission.csv` (500,500 rows). Angles are in radians.

## Run the search
```
caffeinate -i python3 search.py --seed submission.csv --hours 12 --workers 6 --all --slice 180
python3 search.py --seed submission.csv --merge-only   # writes submission_improved.csv
```
Improved packings are saved in `search_out/`. A packing is kept only if it passes an exact separating-axis overlap check with zero tolerance and has a smaller container than the seed.

## Notes
- Puzzles above n = 100 are not searched directly; they improve through L-extension from smaller ones.
- Results vary between runs. Gains are small and not guaranteed.
