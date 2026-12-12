# Replicarea experimentului RNN din paper (Fig. 2)

Scripturile din acest folder rulează experimentul cu RNN pe 3-bit flip-flop exact ca în paper,
folosind codul, config-urile și ancorele autorilor
([github.com/Ann-Huang-0/hessian-null-space-continuation](https://github.com/Ann-Huang-0/hessian-null-space-continuation)),
apoi compară rezultatele noastre cu walk-urile publicate de ei.

Toate comenzile se rulează din folderul principal al proiectului.

## 1. Pregătire (o singură dată)

```
bash replication/setup.sh
```

Descarcă codul autorilor în `external/hnc-authors` și adaugă dependențele `pyyaml` și `pot`.

## 2. Walk-urile

```
bash replication/run_walks.sh quick      # test: ancora 0, câte 30 de pași (câteva minute)
bash replication/run_walks.sh anchor0    # ancora 0: 1 flattest + 3 neghidate + 3 CKA
bash replication/run_walks.sh full       # ancorele 0–4, ca în paper (35 de walk-uri)
```

Opțiuni:

- `--jobs 2` rulează două walk-uri în paralel;
- `--dsa` adaugă walk-urile ghidate de DSA (cer `uv pip install git+https://github.com/mitchellostrow/DSA`).

Fiecare walk scrie `runs/<mod>/<nume>.pt` și un log în `runs/<mod>/logs/`. Progresul îl vezi cu
`tail -f runs/fig2/logs/a0_cka_k0.log`. Dacă oprești scriptul, la repornire walk-urile terminate
sunt sărite, iar cel întrerupt continuă de la ultimul checkpoint (la fiecare 50 de pași).

Scriptul folosește automat GPU-ul dacă PyTorch îl vede (`--device cpu` sau `--device cuda` îl forțează)
și afișează la început ce GPU a găsit. Pe GPU poți rula mai multe walk-uri deodată cu `--jobs 3`:
modelul e mic și încap ușor în memorie.

Cât durează: autorii raportează pe GPU ~15 min pentru un walk neghidat și ~40 min pentru unul CKA.
Pe un RTX 3080 walk-ul neghidat (float32) ar trebui să fie la fel de rapid, dar walk-urile CKA și DSA
lucrează în float64, unde plăcile de gaming sunt mult mai lente decât GPU-urile de datacenter, deci
pot dura mai mult. Pe laptop (CPU), estimativ 1–2 ore pe walk.

**PyTorch cu CUDA.** Pe Windows, `torch` instalat direct din PyPI nu are suport CUDA. Verifică cu
`uv run python -c "import torch; print(torch.cuda.is_available())"`; dacă afișează `False`, instalează
varianta CUDA (vezi pytorch.org, de exemplu indexul `cu124`). Scripturile `.sh` merg pe Linux, WSL
sau Git Bash.

## 3. Analiza

```
uv run python replication/analyze.py              # după anchor0 / full
uv run python replication/analyze.py --runs runs/quick
```

Funcționează și înainte de a rula ceva: dacă nu găsește walk-uri proprii, analizează doar walk-urile
autorilor. Rezultatele apar în `results/replication/`:

| Fișier | Conținut |
|---|---|
| `summary.md` | tabel pe tip de walk, ale noastre lângă ale autorilor |
| `endpoints.csv` | un rând pe walk: acuratețe, potrivirea predicțiilor, CKA, distanța în ponderi, puncte fixe |
| `anchors.md` | spectrul Hessianei la fiecare ancoră (λ_max, participation ratio, fracția plată) |
| `fig_loss.png` | loss-ul păstrat pe parcursul walk-urilor |
| `fig_cka_distance.png` | 1 − CKA față de distanța în ponderi, cu seed-urile antrenate independent |
| `fig_fixed_points.png` | punctele fixe stabile la capătul walk-urilor |
| `fig_spectrum.png` | spectrele Hessianei ancorelor |

Calculul spectrelor e partea cea mai lentă a analizei (~1 minut pe ancoră); îl poți sări cu `--skip-spectrum`.

## 4. Opțional: reantrenarea ancorelor

```
bash replication/train_anchors.sh
uv run python replication/analyze.py --retrained runs/anchors
```

Reantrenează ancorele 0–4 cu rețeta autorilor (un batch fix de 256 de trial-uri, Adam, lr 10⁻³,
oprire sub 5 × 10⁻⁵). Walk-urile folosesc ancorele autorilor; reantrenarea arată doar că rețeta de
antrenare dă rețele cu același spectru și aceleași 8 puncte fixe.

## Ce e diferit față de `hnc_rnn.py`

`hnc_rnn.py` e implementarea noastră simplificată. Setup-ul exact al autorilor diferă prin:
antrenare pe un batch fix (nu batch-uri noi la fiecare pas), walk-ul neghidat pe Hessiana completă
cu direcțiile de rotație a neuronilor excluse, walk-uri de 600 de pași, recalculare la fiecare 20 de
pași și 200 de iterații CG.
