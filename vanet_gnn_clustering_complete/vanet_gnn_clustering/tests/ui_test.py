"""Browser (UI) test of results/dashboard.html using Playwright + headless Chromium.

    pip install playwright && playwright install chromium
    python tests/ui_test.py

Leaflet and the road lookup need internet, so this test replaces them with tiny stubs; it therefore tests the
dashboard's own logic (simulation, clustering, cluster heads, controls, input validation), not the map tiles.
"""
import json, math, os, sys

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    print("SKIPPED: playwright is not installed (pip install playwright && playwright install chromium)")
    sys.exit(0)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = "file://" + os.path.join(HERE, "results", "dashboard.html")
STUB = r"""
window.L = (function(){
  function map(id){ const el=document.getElementById(id); let c=[0,0], z=14, h={};
    const m={ setView(cc,zz){ c=cc; if(zz) z=zz; (h.move||[]).forEach(f=>f()); return m; }, getContainer(){return el;}, getZoom(){return z;},
      on(ev,f){ ev.split(' ').forEach(e=>{(h[e]=h[e]||[]).push(f)}); return m; }, removeLayer(){},
      latLngToContainerPoint(ll){ const mpp=156543.03392*Math.cos(c[0]*Math.PI/180)/Math.pow(2,z);
        return {x: el.clientWidth/2+(ll[1]-c[1])*111320*Math.cos(c[0]*Math.PI/180)/mpp, y: el.clientHeight/2-(ll[0]-c[0])*111320/mpp}; } };
    return m; }
  return { map, tileLayer(){ return { addTo(){ return this; } }; } };
})();"""
pts = [[-122.2005 + 0.3 * (i / 200) + 0.01 * math.sin(i / 200 * 12), 37.7516 - 0.34 * (i / 200)] for i in range(201)]
OSRM = json.dumps({"routes": [{"geometry": {"coordinates": pts}}]})
results, errors = [], []


def check(name, cond, info=""):
    results.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{info}]" if info else ""))


def setv(pg, i, v):
    pg.fill("#" + i, str(v)); pg.dispatch_event("#" + i, "input")


def run_sim(pg, n, v, k=6, dur=420):
    setv(pg, "n_n", n); setv(pg, "n_v", v); setv(pg, "n_k", k); pg.select_option("#dur", str(dur))
    pg.click("#run")
    pg.wait_for_function("(()=>{const t=document.getElementById('status').textContent;return t.startsWith('Done')||t.startsWith('Error')||t.startsWith('Need')||t.startsWith('Vehicles must')})()", timeout=120000)
    return pg.inner_text("#status")


with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 900})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.route("**/leaflet.js", lambda r: r.fulfill(body=STUB, content_type="application/javascript"))
    pg.route("**/leaflet.css", lambda r: r.fulfill(body="", content_type="text/css"))
    pg.route("**/router.project-osrm.org/**", lambda r: r.fulfill(body=OSRM, content_type="application/json", headers={"access-control-allow-origin": "*"}))
    pg.route("**/*.png", lambda r: r.abort())
    pg.goto(PAGE); pg.wait_for_timeout(1500)
    # --- project-run mode ---
    check("TC01 page loads and animates", pg.evaluate("window.__dash.nV()") > 0)
    check("TC02 five methods listed", pg.locator("#chips .chip").count() == 5)
    check("TC03 results table has 5 method rows", pg.locator("#tbl tr.row-m").count() == 5)
    check("TC04 cluster-head table has 4 strategies", pg.locator("#chtbl tr").count() == 5)
    pg.wait_for_timeout(600)
    check("TC05 cluster-head count shown", pg.inner_text("#c_ch").strip().isdigit(), pg.inner_text("#c_ch"))
    pg.evaluate("window.__dash.selectMethod('KMEANS')"); pg.wait_for_timeout(500)
    check("TC06 switching method updates the table selection", "KMEANS" in pg.evaluate("window.__dash.method()"))
    pg.click("#play"); t1 = pg.evaluate("window.__dash.T"); pg.wait_for_timeout(500)
    check("TC07 pause stops time", abs(pg.evaluate("window.__dash.T") - t1) < 1e-6)
    pg.click("#play")
    # --- custom simulation ---
    pg.click("#src_live")
    st = run_sim(pg, 150, 104)
    check("TC08 custom simulation 150 vehicles @104 km/h", st.startswith("Done") and pg.evaluate("window.__dash.nV()") == 150, st)
    pg.wait_for_timeout(700)
    check("TC09 live clusters computed", pg.evaluate("window.__dash.stats().clusters") >= 2)
    s = pg.evaluate("window.__dash.summary()")
    check("TC10 stability values valid", all(0 <= s[m]["stability_score"] <= 1 for m in s))
    st = run_sim(pg, 40, 60, k=4)
    check("TC11 small scenario (40 vehicles, K=4)", st.startswith("Done") and pg.evaluate("window.__dash.nV()") == 40, st)
    st = run_sim(pg, 300, 130, k=8, dur=300)
    check("TC12 large/fast scenario (300 vehicles @130 km/h)", st.startswith("Done") and pg.evaluate("window.__dash.nV()") == 300, st)
    cm = json.loads(pg.evaluate("JSON.stringify(window.__dash.chmetrics())"))
    prop, rnd = cm["GNN-T"]["Proposed"], cm["GNN-T"]["Random"]
    check("TC13 Proposed CH changes less often than Random", prop["ch_change_rate_pct"] < rnd["ch_change_rate_pct"], f'{prop["ch_change_rate_pct"]:.0f}% vs {rnd["ch_change_rate_pct"]:.0f}%')
    st = run_sim(pg, 10, 100)
    check("TC14 too few vehicles is rejected", st.startswith("Vehicles must"), st)
    st = run_sim(pg, 25, 100, k=12)
    check("TC15 vehicles < 3 x K is rejected", st.startswith("Need at least"), st)
    pg.click("#src_proj"); pg.wait_for_timeout(500)
    check("TC16 switching back to the project run", pg.evaluate("window.__dash.nV()") == 150)
    check("TC17 no JavaScript errors", not errors, "; ".join(errors)[:200])
    b.close()
ok = sum(r for _, r in results)
print(f"\n{ok}/{len(results)} UI tests passed")
sys.exit(0 if ok == len(results) else 1)
