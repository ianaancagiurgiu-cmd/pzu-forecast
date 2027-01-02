# pzu-forecast: Forecast PZU România D+1

Prognoză a prețului PZU (zona RO) pe 96 de intervale de 15 min, cu interval de încredere 90%.

## Stadiu
- [x] **A. Fundație**: config, schemă DB (SQLite/Postgres), clienți ENTSO-E și Open-Meteo
- [x] **B. Date**: `scripts/backfill.py`, generator de date sintetice, raport de calitate
- [x] **C. Features + baseline**: feature-uri anti-leakage, baseline-uri naive
- [x] **D. LightGBM + walk-forward + conformal prediction** (`scripts/run_backtest.py`, `scripts/train.py`)
- [x] **E. Automatizare**: `python -m pzu.pipeline daily|evaluate|retrain` + workflow-uri GitHub Actions
- [x] **F. API FastAPI + dashboard**: `uvicorn pzu.api.main:create_app --factory`, pagina `/`
- [ ] G. Backtest complet și raport

## Decizii de design
- **Fără prețuri D+1 ale vecinilor ca input**: se publică după gate closure (12:00 CET), deci nu
  există la ora prognozei. Vecinii intră ca lag-uri (24h, 7 zile). Verificat prin `verify_no_leakage`.
- Timestamp-urile se stochează în **UTC**; ziua de livrare se definește în `Europe/Bucharest`
  (92/96/100 intervale la schimbarea orei).
- Sursa de prețuri v1: ENTSO-E (A44). OPCOM e opțional (necesită cont plătit).
- Tabelul `prices_actual` are coloana `zone` (RO + vecini) față de spec, care avea doar RO.

- **Antrenare doar pe date reale**: `train.py` și `run_backtest.py` refuză să pornească dacă DB conține
  rânduri `SYNTHETIC`. Datele sintetice servesc doar testelor de cod (`--smoke-test`).
- **Istoric 24 de luni** (minim 12 ca să acopere toate sezoanele); fereastra de antrenare (60/180/365 zile)
  se alege din backtest, nu se presupune.
- **Intervale de încredere**: pentru 90% se folosește cuantila 90% a |erorii| (spec-ul indica 95%, ceea ce
  ar da ~95% acoperire), cu calibrare „onestă" (doar erori din zilele anterioare) și cuantile pe oră.

- **Capacități RO↔HU**: ENTSO-E nu publică NTC pentru această graniță (Core, flow-based), deci
  `capacity_hu_ro_mw`/`capacity_ro_hu_mw` nu sunt folosite. Rămân RO↔BG.
- **Rezoluție mixtă la tranziția orar→15 min** (sept. 2025): `to_15min` o tratează explicit.

## Automatizare (GitHub Actions): fără costuri, fără server
Workflow-urile din `.github/workflows/` rulează zilnic/săptămânal (ore în UTC, ca să acopere 06:00 ora României
vara și iarna). Job-urile sunt **idempotente**: reîncearcă pe parcursul dimineții dacă datele D+1 nu sunt încă
publicate, iar ultima încercare (`--final`) dă eroare vizibilă.

**Persistență gratuită:** baza de date (SQLite, ~9 MB comprimat) se păstrează ca fișier atașat release-ului
`data-latest` (`scripts/ci_db.sh`), suprascris la fiecare rulare doar dacă s-a schimbat. Modelul antrenat e în DB
(tabelul `model_store`). Fiecare rulare atașează și `dashboard.html`, o pagină autonomă (date incluse) care se
deschide direct în browser.

**Configurare (o singură dată):**
1. Unifică branch-ul în `main` (workflow-urile programate rulează doar de pe branch-ul implicit).
2. Settings → Secrets and variables → Actions → secret `ENTSOE_TOKEN`.
3. Actions → **Bootstrap** → Run workflow (~1 oră: istoric 24 luni + primul model).

Apoi totul rulează singur. Dashboard-ul: Releases → `PZU data` → `dashboard.html`.
Alternativ, pe un server propriu: Postgres (`DATABASE_URL`) + `docker compose up`.

## API
Fiecare interval include și `mean_7d_price` (media pe 7 zile la aceeași oră) și `blend_price` (mix 50/50 cu modelul),
semnale simple care, în simulările pe baterie, au avut valoare comparabilă cu modelul.
`GET /api/v1/forecast/pzu?date=YYYY-MM-DD`, `/summary`, `/export?format=csv|xlsx`, `/api/v1/forecast/dates`,
`/api/v1/accuracy?days=30`, `/health`. Dashboard la `/`. **Fără autentificare** în v1: nu expune API-ul public.

## Model „de dimineață” (v2): ce folosește și de ce
Prognozele ENTSO-E de producție solară și eoliană pentru D+1 **nu sunt publicate nici după gate closure** (verificat
live pe 21 oct 2026, ora 13:03 a României), deci nu pot fi intrări pentru o prognoză de dimineață. Prima versiune le
folosea și rezultatele ei erau puțin optimiste. Modelul de producție folosește acum doar ce există sigur la 06:00:
prognoza de consum D+1, calendarul și prețurile din zilele trecute (RO și vecini, lag-uri). Vremea din România și capacitățile de
interconexiune nu au îmbunătățit rezultatele și au fost scoase (`PRODUCTION_FEATURES`). Vremea din toată Europa a
fost adăugată ulterior, vezi secțiunea „Vremea din Europa”. Pe 23 iul – 20 oct 2026: eroare medie ~29,4 EUR/MWh (față de 27,7 cu date indisponibile,
33,9 pentru media pe 7 zile și 32,9 pentru prețul de ieri). Detalii: `reports/experiments_morning.json`.
Atenție: regula „reduc producția când prețul prognozat e negativ” bazată pe model a pierdut bani la parcuri
în simulare; nu o folosi.

## Limite superioare (`scripts/production_oracle.py`, 668 de zile): ce informație ar ajuta, în principiu?
Testăm modelul de dimineață (M) cu informație pe care **nu o avem dimineața**, ca să aflăm cât ar putea câștiga:

| Intrare suplimentară | MAE | MAE iarna | Baterie (tot) | cu mix 50/50 |
|---|---|---|---|---|
| Niciuna (M, modelul de producție) | 24,9 | 26,9 | 82,4% | 86,3% |
| + prognoza operatorilor solar/eolian D+1 (A) | 24,0 | 24,7 | 84,1% | 87,3% |
| + producția solară/eoliană REALĂ a zilei (O) | 24,4 | 25,6 | 83,8% | 87,0% |
| + prețurile REALE ale vecinilor din aceeași zi (N) | **4,1** | 2,8 | 96,9% | 95,4% |

Concluzii: (1) cunoașterea producției solare/eoliene din România, chiar perfectă, aduce cel mult ~0,9 EUR/MWh (3,6%)
și ~1 punct la baterie, deci un lanț vreme → producție → preț nu poate aduce mai mult, iar o estimare proprie ar aduce
mai puțin; (2) prețul României e stabilit **regional** (cuplarea piețelor): cu prețurile vecinilor din aceeași zi eroarea
scade cu 84%, dar acestea apar abia după 12:00. Eroarea rămasă (~25) vine din condiții regionale de mâine pe care nu le
cunoaștem dimineața (gaz, regenerabile din regiune, fluxuri transfrontaliere). Datele de producție reală sunt în
`generation_actual` (`scripts/backfill_production.py`).

## Informație regională (`scripts/region_experiment.py`, 669 de zile): adoptată
Variabile adăugate modelului de dimineață (R3): prețurile de ieri și de acum 7 zile din AT, DE, CZ, HR, SI, GR, media și
dispersia regională, și prognoza de consum D+1 a vecinilor (HU, BG, RS, SK):

| | MAE | MAE iarna | Baterie (tot) | iarna | cu mix 50/50 |
|---|---|---|---|---|---|
| Modelul simplu (M) | 24,9 | 26,9 | 82,4% | 63,6% | 86,2% |
| + prețuri regionale (R1) | 24,9 | 26,9 | 83,5% | 65,4% | 86,9% |
| + consum vecini (R2) | 24,3 | 25,8 | 83,6% | 68,4% | 86,8% |
| **Ambele (R3), în producție** | **24,0** | **25,2** | **84,6%** | **69,7%** | 86,9% |

Plasă de siguranță: dacă prognoza de consum a vecinilor lipsește la momentul rulării, se folosește modelul simplu (M),
antrenat în paralel (`variant` = `main` / `fallback` în `features_used`). Variabilele regionale se folosesc la
antrenare doar dacă au istoric suficient. Date: `scripts/backfill_region.py` (workflow `Backfill regiune`).

## Limită superioară pentru producția REGIONALĂ (`scripts/region_oracle.py`, 668 de zile)
Dacă am ști (perfect) producția solară/eoliană de mâine din RO și din 10 piețe din regiune (HU, BG, RS, SK, AT, DE, CZ,
GR, HR, SI): MAE 24,1 → **21,7** (−10%; iarna 25,2 → 22,9; vara 20,9 → 18,9), baterie 84,4% → 86,4% (cu mix: 87,1% →
87,8%). Doar Romania, perfect: ~−2%. Deci producția regională contează mai mult decât cea locală, dar tavanul rămâne
~10% din eroare. O estimare din prognoze meteo ar aduce mai puțin. Date: `scripts/backfill_region_generation.py`
(tabelul `region_generation`). Rezultate: `reports/region_oracle.json`.

## Actualizări ale prognozei pe parcursul dimineții
Prognoza pentru ziua următoare se regenerează dacă **s-au schimbat datele cunoscute** (prognoza de consum a României,
prognoza de consum a vecinilor, ultimul preț cunoscut), nu doar la trecerea de la varianta de rezervă la cea completă.
Programul reține o amprentă a datelor folosite (`inputs_hash`) și rulează la mai multe ore (inclusiv ~12:30 ora
României). **După 13:00 ora României (12:00 CET, închiderea pieței) nu mai actualizează**, ca să nu apară o cifră nouă
după ofertare. Fiecare versiune se păstrează în `forecast_history`; API: `/api/v1/forecast/pzu/versions?date=`, iar
dashboard-ul arată versiunile și, când apare prețul oficial, eroarea fiecăreia. Astfel se poate verifica pe zile reale
dacă versiunea de la 12:30 e mai bună decât cea de la 07:00.

## Ponderarea zilelor recente (`scripts/recency_weights.py`, 670 de zile, toate anotimpurile): neadoptată
Pondere = 0,5^(vârstă/half-life). „Ieri de 3 ori mai important decât acum 50 de zile” ≈ half-life 30.

| Variantă | MAE | MAE iarna | Baterie (tot) | cu mix |
|---|---|---|---|---|
| Fereastră 60 zile, uniform (producție) | 24,1 | 25,2 | 84,3% | 86,9% |
| 60 zile, half-life 20 / 30 / 45 | 24,1 / 24,0 / 24,1 | 25,1 / 24,9 / 25,2 | 84,6 / 84,8 / 84,3% | 87,1% |
| 120 zile, half-life 30 / 60 | 23,6 / 23,6 | 25,5 / 25,3 | 84,7 / 84,5% | 87,0 / 86,8% |
| 180 zile, half-life 30 / 60 | 23,5 / 23,5 | 25,3 / 25,4 | 84,3 / 84,8% | 87,0 / 86,9% |

Diferențele pe aceleași zile de test sunt în zona zgomotului (MAE ±0,1 la fereastra de 60 de zile; −2% la ferestre
lungi, doar vara; valoarea pe baterie neschimbată), deci nu s-a schimbat nimic în producție. Reantrenarea zilnică
acoperă deja nevoia de a învăța din ultimele zile.

## Reantrenare zilnică
Modelul se refit-uiește o dată pe zi, la prima rulare reușită a dimineții (secunde), pe ultimele 60 de zile **anterioare
zilei prognozate** (nu antrenează niciodată pe ziua pe care o prognozează, nici la re-rulări târzii). Calibrarea
intervalelor de încredere (backtest 90 de zile, ~2–3 min) se recalculează o dată pe săptămână. La eșec, se folosește
modelul existent. Măsurat pe ultimele 200 de zile (`scripts/refit_frequency.py`): eroare 27,1 zilnic, 28,0 săptămânal,
29,3 lunar; prognoza rămâne mai puțin în urmă pe trend (bias −4,0 față de −5,8 și −9,5). Valoarea pe baterie aproape
neschimbată (85,6% / 84,7% / 84,5%).

## Teste de îmbunătățire pe tot istoricul (`scripts/improvements.py`, 671 de zile, toate anotimpurile)
Eroarea medie și valoarea pe baterie (10 MW / 2h, % din câștigul cu prevedere perfectă), antrenare pe 60 de zile:

| Variantă | MAE | Baterie, tot | iarna | vara |
|---|---|---|---|---|
| Prețul de ieri | 28,3 | 81,2% | 60,2% | 87,5% |
| Media pe 7 zile | 28,3 | 86,8% | 71,3% | 90,5% |
| Model de producție (V0) | 24,9 | 82,7% | 63,2% | 87,6% |
| + corecție cu erorile ultimelor 7 zile (V1) | 27,0 | 80,3% | 57,4% | 85,8% |
| Modele separate pe zone orare (V2) | 25,6 | 80,9% | 60,1% | 87,2% |
| Nivel zilnic + formă a zilei (V3) | 25,9 | 83,6% | 66,7% | 88,8% |
| **Mix 50/50 model + medie 7 zile** | **24,6** | **86,6%** | 69,6% | 90,7% |

Nicio îmbunătățire (V1–V4) nu bate media pe 7 zile la valoarea pe baterie. Mixul 50/50 are cea mai mică eroare și
aceeași valoare ca media pe 7 zile, deci domină modelul simplu pe ambele măsurători. Erori pe zone orare: cele mai
mari la prânz și seara; modelul subestimează vârfurile și supraestimează prețurile mici.

## Raport de valoare
`python scripts/value_report.py` simulează decizii (baterie 10 MW 2h/4h, parc solar/eolian 100 MW) luate cu prognoza,
evaluate la prețurile reale, și le compară cu strategii simple („prețul de ieri”, media pe 7 zile). Activele sunt
ipotetice; ENTSO-E nu publică producția pe centrale individuale pentru România, deci parcurile folosesc profilul
național real. Rezultatul actual e în `reports/value_report.html`.

## Experimente de îmbunătățire (`scripts/experiments.py`)
Protocol: variantele se compară pe o perioadă de dezvoltare (24 apr – 23 iul 2026) și se confirmă o singură dată pe
holdout (23 iul – 20 oct 2026). Valoarea se măsoară pe baterie (10 MW / 2h), nu doar prin eroare.
Variante: variabile noi (forma zilei precedente, lag 48h/14z), țintă „corecție la media pe 7 zile”, obiective L1/Huber,
mix 50/50 cu media pe 7 zile. **Niciuna nu a bătut media pe 7 zile pe valoarea bateriei** (86–88% din plafon, față de
88–90% pentru media pe 7 zile), deși eroarea medie scade de la ~33 la ~27 EUR/MWh. Variabilele noi nu au ajutat
și rămân doar experimentale (`EXPERIMENTAL`). Concluzie: în piața asta forma zilei e foarte persistentă; un
forecast mai bun cere informație nouă (indisponibilități, combustibili), nu mai multă ingineria acelorași date.
Rezultate: `reports/experiments_base.json`.

A doua rundă (`--set extras`): producție reală pe tipuri (nuclear, hidro, gaz, cărbune; lag 24h) și indisponibilități
de centrale RO/HU/BG, reconstruite „as-of” 06:00 (doar documente create până atunci, cu ultima revizie cunoscută și
anulările respectate). Nici ele nu au îmbunătățit valoarea bateriei (85,9–86,8% din plafon față de 86,7–86,8% pentru
referință; media pe 7 zile 87,7–89,5%) și au redus eroarea cu cel mult ~0,5 EUR/MWh, în zona zgomotului.
Rezultate: `reports/experiments_extras.json`. Datele rămân în DB (`generation_actual`, `outages`), dar nu sunt
folosite de modelul de producție.

## Rulare
```bash
pip install -e ".[dev]"
cp .env.example .env              # completează ENTSOE_TOKEN
python scripts/backfill.py --synthetic --days 120   # fără token, date sintetice
python scripts/backfill.py --months 24              # date reale
python scripts/run_backtest.py --windows 60,180,365 # backtest pe date reale
python scripts/train.py                             # model final -> models/
pytest
```
Datele sintetice servesc doar la dezvoltare: metricile pe ele nu spun nimic despre piața reală.
Clientul ENTSO-E nu a fost testat pe API-ul real (lipsește tokenul), doar pe răspunsuri simulate.


## Vremea din Europa ca indicator (`src/pzu/weather.py`, 479 de zile walk-forward): adoptată
Verificare (Open-Meteo, 24 de luni; producția reală de la ENTSO-E): prognoza arhivată față de vremea reală are corelație
zilnică 0,99 (vânt, radiație), 1,0 (temperatură). Producția solară din România corelează 0,87 cu radiația, cea eoliană
0,86 cu vântul din Dobrogea. Prețul României însă **nu** urmează vremea de la noi (corelație cu vântul din Dobrogea 0,03,
cu radiația −0,33): se formează regional. Prețul german corelează −0,44 cu vântul din nord-vestul Europei.
Episodul 25–30 oct 2026: vântul din NV Europei 13,7 → 5,4 m/s, prețul german 13 → 314 EUR/MWh, România a urmat (în
România bătea vântul puternic, 1,7–2 GW eolian, dar prețul a fost cel mai mare din lună).

Test (variabile de vreme din prognoze arhivate, ce se știa dimineața; baza fără vreme = modelul de producție):

| Variabile | MAE | Baterie | Zile mai bune |
|---|---|---|---|
| Fără vreme | 25,76 | 81,9% | – |
| + vreme România (4 puncte) | 26,27 | 83,4% | – |
| **+ vreme Europa (23 puncte, 8 grupe, 20 variabile)** | **24,96** | **83,8%** | 288/479 |
| + aceeași vreme, dar REALĂ (limită superioară) | 25,17 | 83,6% | – |
| set compact (3–5 variabile) | 25,5–25,6 | 82,6–83,2% | 261–264/479 |

Câștig mediu 0,81 ± 0,57 EUR/MWh (95%), mai mare în a doua jumătate a perioadei (1,37) decât în prima (0,25); cu mixul
50/50 câștigul la baterie dispare (84,66 → 84,88). Setul compact nu e semnificativ. Pe 28–29 oct 2026: 58,5 → 49,9 și
47,1 → 33,6. Deci câștig real dar mic; îl urmărim live.

Pe scurt: 23 de puncte (RO, HU, BG, RS, GR, DE ×3, PL, CZ/AT, DK, NL, NO, SE, FR, ES, IT ×2, GB, IE) → grupe (vânt NV și
S, radiație centru și SE, temperatură UE/RO/nord, nori) → medii orare, medii zilnice, schimbare față de ziua precedentă.
Prognoza se descarcă la fiecare rulare (`openmeteo.fetch_europe`, o singură cerere) în `weather_fc`; istoricul de antrenare
este prognoza arhivată (`scripts/fetch_weather_history.py` + `import_weather.py`, workflow-uri `Fetch weather history` și
`Import weather history`). Trepte de siguranță (`variant`): `main` (cu vreme) → `noweather` (dacă prognoza de vreme
lipsește) → `fallback` (dacă lipsește consumul vecinilor). Atenție: istoricul vine din „historical forecast” (cea mai
bună prognoză a zilei respective), prognoza live de la 06:00 poate fi puțin mai slabă. Gazul (TTF) nu a ajutat
(`scripts/fetch_gas.py`: 27,14 → 27,60).

Prognoza de vreme pe mai multe zile (480 de zile, aceleași reguli; `D+2..D+4` și zilele anterioare ca variabile): **fără
câștig** (MAE 25,73 în producție; +zilele următoare 25,85; +zilele anterioare 26,03; ambele 26,40). Testul folosește
valorile arhivate, mai bune decât o prognoză reală la 2–4 zile, deci e o limită superioară: neadoptat.


## Audit după 26 de zile live (21 oct – 15 nov 2026) și modelul v3
Live: MAE 40,2 EUR/MWh (media pe 7 zile 51,1; prețul de ieri 45,7), la fel ca walk-forward-ul pe aceeași perioadă
(39,3): piața a fost foarte agitată (180–410 EUR/MWh). Probleme găsite: (1) GitHub pornește doar ~5 din 14 rulări
programate, prima pe la 12:45; 6 prognoze au fost făcute după închiderea pieței; (2) intervalul de 90% acoperea 79%;
(3) mixul 50/50 cu media pe 7 zile e mai slab decât modelul (27,3 față de 26,3 pe 400 de zile): nu devine prognoza
principală; (4) simularea de baterie dă doar ~34–38% din optim pe aceste zile, la fel și în walk-forward (perioadă cu
ecart mic și salturi mari), nu e o eroare.

Teste pe 400 de zile (walk-forward, reantrenare săptămânală, 400 de arbori, cu vremea din Europa):

| Variantă | MAE | Ultimele 30 de zile | Baterie |
|---|---|---|---|
| v2: 60 de zile, prezice prețul | 26,31 | 39,29 | 81,3% |
| 365 de zile, prezice prețul | 24,04 | 37,59 | 82,3% |
| 365 de zile, prezice schimbarea față de ieri | 23,55 | 36,11 | 81,7% |
| **v3: media celor două (în producție)** | **23,25** | **35,85** | **82,5%** |
| 240 de zile / 730 de zile (cel mai bun) | 23,73 / 24,00 | 35,43 / 39,29 | – |
| obiectiv L1 în loc de L2 (365, schimbare) | 23,44 | 37,42 | 82,0% |

v3 față de v2: −3,06 ± 0,86 EUR/MWh (−11,6%), mai bun în 256 din 400 de zile și în toate cele patru sferturi ale
perioadei. Varianta a fost aleasă dintre ~20 testate pe aceleași date, deci câștigul real va fi ceva mai mic.
Implementare: `M.PairModel` / `M.fit_pair`, `M.WINDOW_DAYS = 365`; un model salvat cu alte setări (`ModelBundle.config`)
se reantrenează complet la prima rulare. Reantrenarea rămâne zilnică.

Intervalul de încredere se calibrează acum pe erorile reale ale prognozelor din ultimele 14 zile
(`pipeline.recent_conformal`), nu pe 90 de zile: acoperire 89,5% (cea mai slabă lună 84,5%, față de 76%), lățime +5%.
Alte schimbări: dacă prognoza de consum a României lipsește se folosește cea din săptămâna trecută
(`estimate_missing_load`, prognoză preliminară); `forecast_accuracy.on_time` marchează prognozele făcute după 13:00.
Rămâne de rezolvat ora rulării (declanșare externă, GitHub întârzie programările cu ore).

Teste ulterioare pe v3 (400 de zile, reantrenare la 14 zile; baza 23,74): numărul de arbori contează – 1000 (cât era în
producție) dă 24,01 (−0,26 ± 0,10 față de 400), 200 dă 23,60 (+0,14 ± 0,12), deci `n_estimators = 200`. Fără câștig
semnificativ: gazul TTF (+0,14 ± 0,31, negativ în prima jumătate), variabile pentru forma zilei/vârful de seară
(+0,34 ± 0,44), frunze 15/63, minim 100 pe frunză, 50% din coloane, ritm 0,03 – neadoptate.
Alertă: `python -m pzu.pipeline check` (cod 3 = lipsește prognoza de mâine); workflow-ul `Daily forecast` deschide un
issue „Prognoza lipseste” la rulările de dinaintea închiderii pieței și îl închide când prognoza apare.

## Test în doi pași: vreme → producție → preț (`scripts/two_stage_experiment.py`, 400 de zile): neadoptat
Pasul 1 estimează din prognoza de vreme producția eoliană și solară pe zone (RO, DE, PL, HU, AT, CZ, BG; producția reală
ENTSO-E pe 25 de luni, `Fetch region production`), out-of-sample în timp. Corelații estimare/real (orar): solar 0,94–0,98,
eolian 0,91 DE, 0,76–0,79 RO/PL/BG, 0,46–0,56 AT/HU/CZ. Pasul 2 adaugă modelului v3 producția estimată, consumul minus
regenerabile (pe zone și pe regiune) și ponderea regenerabilelor:

| Variantă | MAE | Ultimele 30 de zile | Intervale corecte (±20% sau ±20 €) | Câștig față de v3 |
|---|---|---|---|---|
| v3 (în producție) | 23,33 | 33,20 | 74,2% | – |
| + producție estimată România | 23,57 | 34,03 | 73,5% | −0,24 ± 0,26 |
| + producție estimată regiune | 23,51 | 34,12 | 73,7% | −0,18 ± 0,36 |
| + producție REALĂ regiune (limită superioară) | 23,20 | 33,94 | 73,9% | +0,13 ± 0,44 |

Nici producția reală, cunoscută perfect, nu mai aduce un câștig semnificativ: vremea din toată Europa (v3) conține deja
informația pe care ar aduce-o producția (testul similar din octombrie, pe modelul fără vreme, dădea −10%).

## Capacitatea disponibilă: centralele oprite (`scripts/outage_experiment.py`, 400 de zile): neadoptat
Indisponibilitățile anunțate pe ENTSO-E (A80; RO 544, HU 8.163, BG 425, RS 687 documente pe ~26 de luni), doar cele
create până la 06:00 în ziua dinainte, ultima revizie, fără cele anulate; MW indisponibili pe zone și tipuri (total,
nuclear, hidro, termic, neplanificat). În medie: RO ~534 MW, BG ~856, HU ~244, RS ~198.

| Variantă | MAE | Ultimele 30 de zile | Câștig față de v3 |
|---|---|---|---|
| v3 (în producție) | 23,33 | 33,20 | – |
| + indisponibilități România | 23,43 | 33,16 | −0,10 ± 0,18 |
| + indisponibilități RO, HU, BG, RS | 23,48 | 34,75 | −0,15 ± 0,24 |
| limită: tot ce s-a aflat ulterior | 23,22 | 32,79 | +0,11 ± 0,33 |

Nicio variantă nu e semnificativă. Prețurile din zilele trecute (din România și din regiune), pe care modelul le are
deja, reflectă în mare parte capacitatea scoasă din funcțiune; o oprire nouă și mare, anunțată de pe o zi pe alta, e rară.
Capacitatea interconexiunilor (flow-based, JAO) nu a fost testată.

## OPCOM ca sursă de rezervă pentru prețul României (`src/pzu/ingest/opcom.py`)
În 20–22 nov 2026 ENTSO-E nu a publicat prețurile RO (și HU, DE, HR, SK, GR) pentru ~48 de ore. Fără prețurile zilelor
anterioare, prognoza pentru 22 nov a ieșit 148 în loc de ~202 EUR/MWh. Acum, la fiecare rulare, intervalele RO lipsă se
completează din raportul public OPCOM „Rezultate cuplare PZU” (`rapoarte-pzu-raportMarketResults-export-csv`, fără cont):
preț RO în EUR/MWh pe 15 minute, numerotat în ora pieței (CET), plus fluxurile RO↔HU, RO↔BG și ATC pe granița RO–BG
(tabelul `opcom_results`). Nu se suprascrie nimic din ENTSO-E (`source = OPCOM`). Validat pe 19 nov: 96/96 intervale
identice. Evaluarea folosește și ea OPCOM dacă ENTSO-E e incomplet.

## Mod baterie (`scripts/battery_mode_experiment.py`, 399 de zile walk-forward): adoptat

O baterie nu are nevoie de prețul exact, ci de ordinea orelor: când e cel mai ieftin (încarcă) și când e cel mai scump (descarcă).
Am comparat mai multe semnale după câștigul simulat al unei baterii de referință (10 MW / 20 MWh, randament 85%, 1 ciclu pe zi,
uzură 4 €/MWh, programare optimă după semnal, decontare la prețul real; `value.Battery`, `value.dispatch`).

| Semnal | % din câștigul maxim | €/zi |
|---|---|---|
| media pe 7 zile | 80,7% | 2.341 |
| modelul (v3) | 81,7% | 2.369 |
| mix 50/50 | 82,2% | – |
| **nivelul din model + forma zilei = media (model, model de formă, 7 zile)** | **82,8%** | **2.401** |

Câștigul maxim (știind dinainte prețurile reale) e ~2.900 €/zi. Semnalul ales: +32 ± 17 €/zi față de model și +60 ± 21 €/zi față de media
pe 7 zile (interval 95%, zile pereche); mai bun în ambele jumătăți ale perioadei (79,7% / 84,9%) și în ultimele 30 de zile (50,7% față de 45,2% și 42,1%).
O regulă de „sări peste ziua slabă” nu a adus nimic: programarea optimă oricum nu face ciclul când diferența nu acoperă pierderile.

În producție: `model.fit_shape` (abaterea fiecărui interval față de media zilei) se antrenează odată cu modelul (`CONFIG = "pair365-v2"`),
coloana `battery_price` se salvează la fiecare prognoză, iar `/api/v1/battery?date=` dă programul bateriei de referință și, după publicarea
prețului oficial, câștigul realizat, cel maxim și cel al unei programări după media pe 7 zile. Dashboard: secțiunea „Mod baterie”.

## Zile reci și scumpe (`scripts/cold_spike_experiment.py`, 399 de zile, dec 2026): neadoptat

După saltul de pe 3 dec 2026 (524 €/MWh, eroare 184), am testat trei idei, walk-forward ca în producție:

| Variantă | MAE | iarna | cele mai scumpe 10% zile | 3 dec | baterie |
|---|---|---|---|---|---|
| v3 (producție) | 24,32 | 25,23 | 43,64 | 181 | 81,2% |
| + frig × lipsa vântului (grade de încălzire UE × vânt NV slab) | 24,27 | 25,08 | 42,70 | 170 | 81,4% |
| + gaz TTF (închiderea din D-2, schimbarea pe 7 zile) | 24,14 | 25,57 | 40,98 | 181 | 81,5% |
| model relativ (preț / media pe 7 zile) | 26,23 | 27,66 | 46,88 | 198 | 81,4% |
| media v3 + relativ | 24,57 | 25,66 | 43,62 | 189 | 81,9% |
| media (v3 + relativ), cu frig + gaz | 24,39 | 25,80 | 41,08 | 182 | 81,8% |

Câștigurile față de v3 sunt în zgomot (frig: +0,05 ± 0,16; gaz: +0,18 ± 0,31, dar −0,34 iarna; relativ: −1,91 ± 0,72).
Frigul și vântul erau deja în model; gazul s-a triplat în 2026 (28–34 → ~85 €/MWh), dar lent, iar nivelul e deja prins
prin prețurile recente. Saltul de pe 3 dec (regional: Germania 236 → 556) rămâne ratat de toate variantele.
De retestat gazul când se adună mai multe zile cu gaz scump (pe zilele scumpe: 43,6 → 41,0, nesemnificativ încă).

## Vremea „așa cum era prognozată cu o zi înainte” și nesiguranța între modele (`scripts/prevruns_experiment.py`): neadoptat

Idee din proiectul RoofCast: antrenarea pe Open-Meteo Previous Runs (valoarea din rularea modelului meteo de cu 1 sau 2
zile înainte), nu pe „historical forecast”. Date: `scripts/fetch_weather_prevruns.py` (workflow `Fetch weather previous
runs`), 23 de puncte, din oct 2024, plus ECMWF / ICON / GFS separat. 399 de zile walk-forward; ziua testată folosește
mereu vremea de cu o zi înainte (ce avem dimineața), cu excepția A0.

| Variantă | MAE | iarna | ultimele 30 de zile | baterie |
|---|---|---|---|---|
| A0 antrenat și testat pe historical (testele de până acum) | 24,16 | 24,69 | 39,34 | 81,7% |
| A antrenat pe historical, testat pe vremea de cu o zi înainte (≈ producția) | 24,11 | 24,67 | 40,46 | 81,8% |
| B antrenat pe vremea de cu o zi înainte | 24,27 | 24,77 | 40,66 | 81,2% |
| C antrenat pe vremea de cu două zile înainte | 24,37 | 24,98 | 41,54 | 81,8% |
| D B + nesiguranța vremii (abaterea între ECMWF, ICON, GFS) | 24,06 | 24,63 | 39,96 | 81,3% |

Față de A: B −0,16 ± 0,24, C −0,26 ± 0,33, D +0,05 ± 0,31: nimic. Concluzie utilă: A0 ≈ A, deci testele noastre
nu sunt înfrumusețate de vremea arhivată; diferența dintre MAE pe 400 de zile (~24) și MAE live (~40) vine din perioadă
(ultimele 30 de zile au și în test ~40: prețuri mari, volatile), nu din metoda de test.

## Alt tip de model: liniar (LEAR), ansamblu, reglaj de nivel (`scripts/model_family_experiment.py`, 399 de zile, dec 2026): neadoptat

După ratările din 7 și 10 dec (saltul de pe 10 dec a fost regional: HU 513, BG 468, în timp ce DE a scăzut la 182).
Walk-forward pe 399 de zile (7 nov 2025 – 10 dec 2026), fereastră 365 de zile, reantrenare săptămânală pentru toate variantele;
ponderile au fost fixate dinainte. MAE în €/MWh; „salt” = zile cu media zilei la peste 20% față de ziua precedentă (136 de zile).

| Variantă | MAE | zile cu salt | zile stabile | ±20% | baterie % |
|---|---|---|---|---|---|
| Modelul actual (LightGBM pereche) | **25,3** | **31,7** | **22,0** | **74,0** | 80,9 |
| LEAR (Lasso pe fiecare oră, asinh) | 35,1 | 40,6 | 32,2 | 63,5 | 75,2 |
| Media model actual + LEAR | 27,1 | 32,8 | 24,2 | 71,1 | 79,0 |
| Nivel tras 30% spre media ultimelor 3 zile | 26,5 | 35,1 | 22,1 | 71,4 | 81,0 |
| LEAR cu fereastră de 84 de zile | 64,9 | 70,9 | 61,7 | 47,5 | 54,6 |

Modelul actual e mai bun decât fiecare variantă, cu interval de încredere 95% care nu atinge zero (ex. ansamblul: −1,8 ± 0,9),
inclusiv pe zilele cu salt. Ansamblul a fost mai bun tocmai pe 7 și 10 dec (84 și 136 față de 121 și 183), dar pierde pe ansamblu.

## Vântul din sud-estul Europei (`scripts/se_wind_experiment.py`, 399 de zile, dec 2026): neadoptat

Pe 10 dec saltul a fost în sud-est (HU 513, RO 483, BG 468), în timp ce Germania a scăzut la 182. Eroarea modelului
corelează −0,19 cu schimbarea vântului prognozat în BG/RS/Dobrogea și −0,22 cu schimbarea prognozei eoliene RO (ENTSO-E).
Walk-forward, fereastră 365 de zile, reantrenare săptămânală:

| Variantă | MAE | Ultimele 30 de zile | 10 dec | Câștig față de v3 |
|---|---|---|---|---|
| v3 (în producție) | 25,29 | 50,46 | 183,1 | – |
| + vânt sud-est, media zilei și schimbarea (Open-Meteo, cunoscut dimineața) | 25,13 | 50,10 | 164,1 | +0,15 ± 0,29 |
| + prognoza eoliană RO ENTSO-E (limită: nepublicată dimineața) | 24,88 | 48,39 | 151,1 | +0,41 ± 0,35 |

Câștigul cu date disponibile dimineața nu e semnificativ. Rămâne netestată capacitatea interconexiunilor (JAO, flow-based).

## Audit după 2 luni live (21 oct – 21 dec 2026) și două idei noi (`scripts/audit_experiment.py`, 399 de zile): neadoptate

Live, 63 de zile: MAE 47,0 €/MWh (media pe 7 zile 64,4), fără tendință sistematică (bias −0,3). Eroarea vine din două
părți aproape egale: nivelul zilei (≈34 €/MWh) și forma zilei (≈34). Pe zilele în care prețul mediu sare cu peste 15% față
de ieri (23 din 62), MAE e 60–70 și prognoza rămâne „în urmă” (bias ±48); pe zilele stabile MAE e 35. Eroarea de nivel
nu se repetă de la o zi la alta (autocorelație 0,12), deci o corecție după erorile recente nu ajută (confirmat și de V1 mai sus).
Prognozele de rezervă de la 07:00 (fără consumul vecinilor) au MAE 61 față de 52 pentru versiunea finală.
Intervalul de 90% a acoperit 84,7%.

| Variantă | MAE | ultimele 30 de zile | Crăciun – Bobotează | zile cu sărbători în regiune | baterie |
|---|---|---|---|---|---|
| v3 (în producție) | 26,00 | 55,20 | 14,92 | 22,45 | 79,5% |
| + sărbătorile din DE, AT, HU, BG, CZ, PL și perioada 24 dec – 1 ian | 25,92 | 55,38 | 14,57 | 22,27 | 79,2% |
| forma zilei întinsă ×1,1 / ×1,2 / ×1,3 | 26,74 / 28,22 / 30,23 | – | – | – | 79,5% |

Sărbătorile: +0,08 ± 0,16, nesemnificativ. Forma întinsă: mai rea (−0,74 ± 0,18 la ×1,1). Modelul pare prea „plat”
(variația în zi e cu ~10–20% sub cea reală), dar asta e normal pentru o prognoză care minimizează eroarea medie: vârfurile
nu se știu exact, iar întinderea mărește eroarea când vârful nu cade unde trebuie. La Crăciunul trecut, prognoza a fost în
medie cu ~6% peste real (25 dec +30%, 1 ian +17%).

## Capacitatea interconexiunilor: flow-based Core, JAO (`scripts/jao_experiment.py`, 399 de zile, dec 2026): neadoptat încă

Date: JAO Publication Tool (public, fără cont), pozițiile nete maxime din calculul final D-1 (`maxNetPos`, pe oră): cât
poate importa și exporta România, Ungaria, Slovacia, Croația, Austria, plus granița RO–BG din Core. Descărcare:
workflow `Fetch JAO` (`scripts/fetch_jao.py`, release `jao_maxnetpos.csv.gz`), 793 de zile. Pe 21 dec, datele pentru
22 dec erau publicate la 12:18 ora României (ora exactă a publicării nu e încă verificată).

| Variantă | MAE | ultimele 30 de zile | zile cu salt >15% | 10 dec | 18 dec | baterie |
|---|---|---|---|---|---|---|
| v3 (în producție) | 26,00 | 55,20 | 30,23 | 169,3 | 56,2 | 79,5% |
| + capacitatea României (import/export, schimbarea față de ieri, RO–BG) | 25,55 | 55,53 | 29,48 | 113,2 | 41,4 | 79,7% |
| + România și regiunea | 25,51 | 54,77 | 29,81 | 106,4 | 49,7 | 79,7% |

Câștig +0,45 ± 0,55 (România) și +0,49 ± 0,59 (cu regiunea): pozitiv, dar nu semnificativ. Tot câștigul e în a doua
jumătate a perioadei (−0,03 / +0,94), iar 10 dec e mult mai bine prins (169 → 113). De retestat în ianuarie, cu mai multe
zile; înainte de adoptare trebuie verificat că datele apar înainte de ultima rulare a dimineții.

## Ziua de după o sărbătoare (`scripts/holiday_lag_experiment.py`, 400 de zile, ian 2027): neadoptat

Pe 1 ian 2027 prețul regional a căzut (RO 13–61 €/MWh noaptea și la prânz, Germania 1–11), iar prognoza a fost 78–145.
Pe 2 ian modelul a copiat golul de prânz de pe 1 ian (44 prognozat, 112 real la ora 12) și a ratat seara (92 față de 161).

| Variantă | MAE, toate | zile de sărbătoare | zile de după sărbătoare |
|---|---|---|---|
| v3 (în producție) | 26,93 | 24,31 | 24,35 |
| + indicatori „ieri / acum 7 zile a fost sărbătoare” | 26,85 | 24,68 | 24,71 |
| prețurile de ieri (sărbătoare) înlocuite cu cele de alaltăieri | 27,22 | 24,84 | 25,96 |
| media v3 + înlocuire, doar după sărbătoare | 26,93 | 24,47 | 24,34 |

Nicio variantă nu ajută. Sunt puține exemple (21 de zile după sărbătoare în perioada testată).
