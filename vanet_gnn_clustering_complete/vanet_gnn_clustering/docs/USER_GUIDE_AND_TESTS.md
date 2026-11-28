# User Guide and Test Report

## Install and run (Windows / VS Code)
```
pip install -r requirements.txt
python run.py --runs 5                    # main experiment: results/*.csv and results/figures/*.png
python export_dashboard.py                # builds results/dashboard.html (open in Chrome/Edge, internet needed for map tiles)
python scripts/sweep.py                   # 9-scenario sweep (about 1 minute)
python scripts/prepare_data.py            # dataset cleaning + report
python scripts/collect_dataset.py         # download the real VANET dataset (needs internet; not run in the build environment)
python run.py --data data/mobility.tcl --warmup 0   # run on the real dataset
```

## Dashboard
1. Open `results/dashboard.html`. 2. Click **Custom simulation**. 3. Type vehicles (20-400) and speed (20-160 km/h), press **Run simulation**. 4. Choose a method; yellow **H** = cluster head. 5. Use **Project run** to go back to the Python results.

## Tests
```
python -m unittest discover -s tests -v   # 11 unit tests
python tests/ui_test.py                   # 17 browser tests (needs: pip install playwright && playwright install chromium)
```
| ID | Check | Result |
|---|---|---|
| Unit | ns-2 parsing, CSV vs ns-2 equality, windows, GraphSAGE gradient check, preprocessing, graph statistics, one head per cluster, Lowest-ID rule, Proposed vs Random/Weighted, metric ranges, full pipeline | 11/11 passed |
| TC01-TC07 | page loads, 5 methods, results and head tables, head count, method switch, pause | passed |
| TC08-TC12 | custom simulation: 150 vehicles @104 km/h, 40 vehicles, 300 vehicles @130 km/h, valid metrics | passed |
| TC13 | Proposed head changes less often than Random in the live dashboard | passed |
| TC14-TC15 | input validation (fewer than 20 vehicles, fewer than 3 x K vehicles) | passed |
| TC16-TC17 | switching back to project run, no JavaScript errors | passed |

Known limits: the UI test replaces Leaflet and the road lookup with stubs (no internet in the test), so map tiles are not tested; PDR and overhead are proxies.
