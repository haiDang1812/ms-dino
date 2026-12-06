# TONG HOP SO LIEU — MS-DINO-SAM

Sinh tu dong 2026-09-06. Moi so o day deu doc truc tiep tu log goc;
cot duong dan cho biet lay o dau de kiem chung lai.

**AUPRO da SUA loi chuan hoa** (chia cho fpr_limit thay vi max fpr quan sat).
Moi so AUPRO in truoc 2026-09-05 trong repo deu bi THOI, dung dung lai.

---
## 0. CANH BAO — CO BA PHIEN BAN AUPRO TRONG REPO, DUNG NHAM LA SAI PAPER

1. **Cong thuc CU (loi)** — `compute_pro_with_limit` chia cho `max(fpr) quan sat`
   thay vi cho `fpr_limit`. Thoi phong +0.024 den +0.058. Moi so AUPRO in ra
   TRUOC 2026-09-05 deu dinh loi nay, ke ca trong `transfer_visa*/log.txt`.
2. **Do phan giai 512** — `eval_paper.py` / `eval_transfer.py` mac dinh
   `--aupro_res 512`. Day la con so o bang chinh trong `log.txt`.
3. **Do phan giai 256** — muc `@256` trong log, va toan bo `fix_aupro*.out`.
   Day la giao thuc cac paper VisA / MVTec AD dung.

`fix_aupro.py` KHONG ghi de vao `log.txt` — no in ra file `.out` rieng.

### Bang AUPRO chuan (cong thuc DA SUA)

| run | @512 AUPRO0.30 | @512 AUPRO0.05 | @256 AUPRO0.30 | @256 AUPRO0.05 |
|---|---|---|---|---|
| AD2 day du (69k tok)      | 0.7656 | 0.5696 | 0.8131 | 0.6071 |
| AD2 1 cua so (784 tok)    | 0.5776 | 0.3208 | 0.5972 | 0.3389 |
| MVTecAD1 day du           | 0.8851 | 0.8019 | 0.9057 | 0.8072 |
| MVTecAD1 fair             | 0.9246 | 0.7750 | 0.9326 | 0.7704 |
| VisA day du               | log bi thoi | log bi thoi | 0.8995 | 0.7998 |
| VisA fair (bank 50k)      | log bi thoi | log bi thoi | 0.8730 | 0.6670 |
| VisA fair (bank 2k)       | log bi thoi | log bi thoi | 0.8466 | 0.6492 |

**KHONG NHAT QUAN trong paper hien tai:** bang AD2 dung @512 (0.5696) con bang
VisA dung @256 (0.8995). Phai chon MOT giao thuc cho moi bang, hoac ghi ro do
phan giai o moi bang. Ly le hop ly: theo quy uoc cua tung dataset — VisA/MVTecAD
bao cao @256, AD2 cham tren server o do phan giai goc.

**Trong log cot ghi `AUPRO` la @0.30, cot `AUPRO005` la @0.05.**

---
## 1. MVTec AD 2 — test_public, pipeline day du

Nguon: `paper_eval_v2/log.txt` — `eval_paper.py --data ../data --out ./paper_eval_v2`

```
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1
can              0.5009    0.5874    0.7317    0.9081    0.0016    0.0087    0.5199    0.2544    0.0022
fabric           0.9333    0.9487    0.9249    0.8273    0.1339    0.2270    0.8736    0.7688    0.8789
fruit_jelly      0.9158    0.9709    0.9375    0.9434    0.3592    0.3937    0.8591    0.5560    0.3911
rice             0.7336    0.8969    0.8108    0.9838    0.7930    0.7517    0.6791    0.5628    0.6654
sheet_metal      0.9032    0.9759    0.9249    0.8207    0.2397    0.3316    0.7320    0.5615    0.3535
vial             0.7921    0.8601    0.9369    0.9360    0.4315    0.4203    0.9271    0.7939    0.4158
wallplugs        0.7028    0.7354    0.7965    0.9342    0.3749    0.4208    0.7935    0.5365    0.2262
walnuts          0.9543    0.9712    0.8990    0.9539    0.7154    0.7268    0.7408    0.5228    0.7788
MEAN             0.8045    0.8683    0.8703    0.9134    0.3811    0.4101    0.7656    0.5696    0.4640
```

### Ablation thanh phan (SegF1 pooled)
```
cat                 A1_thr     A2_close      A3_fill       A4_SAM  A5_noGuided     A6_noCtx   A7_noClose
can                 0.0039       0.0038       0.0038       0.0022       0.0031       0.0027       0.0022
fabric              0.1973       0.2005       0.3623       0.8789       0.8632       0.5306       0.8844
fruit_jelly         0.3051       0.3075       0.3075       0.3911       0.3905       0.3512       0.3955
rice                0.7408       0.7399       0.7399       0.6654       0.6472       0.6353       0.6638
sheet_metal         0.3068       0.3075       0.3075       0.3535       0.3519       0.3063       0.3475
vial                0.4070       0.4076       0.4111       0.4158       0.4050       0.3821       0.4252
wallplugs           0.1908       0.1884       0.1884       0.2262       0.1999       0.2752       0.2413
walnuts             0.6637       0.6717       0.6775       0.7788       0.7755       0.6192       0.7626
MEAN                0.3519       0.3534       0.3748       0.4640       0.4545       0.3878       0.4653
```

### SegF1 theo dieu kien chup
```
cat              overexposed        regular        shift_1        shift_2        shift_3        shift_4   underexposed
can                   0.0085         0.0107         0.0036         0.0009         0.0009            nan         0.0105
fabric                0.9329         0.9339         0.9309         0.7788         0.7983            nan         0.9338
fruit_jelly           0.3904         0.4011         0.3826            nan            nan            nan         0.3901
rice                  0.6451         0.6641         0.6603         0.6951         0.6897            nan         0.6409
sheet_metal           0.3539         0.3880         0.3319         0.3367         0.3598            nan         0.3511
vial                  0.4141         0.4405         0.4166         0.4324         0.3828         0.4080         0.4259
wallplugs             0.6148         0.6223         0.2189         0.1329         0.1448            nan         0.6252
walnuts               0.7758         0.7716         0.7752         0.7872         0.7867            nan         0.7764
MEAN                  0.5169         0.5290         0.4650         0.4520         0.4519         0.4080         0.5192
```

---
## 2. Ngan sach dau vao — CHUNG CU CHINH cua luan de

Cung pipeline, chi doi so cua so. `1:28` = MOT cua so 448x448 = 784 token.

```
AD2 day du    (69,264 tok)
nguon: paper_eval_v2/log.txt
lenh : eval_paper.py
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1
MEAN             0.8045    0.8683    0.8703    0.9134    0.3811    0.4101    0.7656    0.5696    0.4640
```
```
AD2 1 cua so  (   784 tok)
nguon: ad2_budget/log.txt
lenh : eval_transfer.py --data ../data --scales "1:28" --overlap 1
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.7370    0.8340    0.8277    0.9051    0.3741    0.4191    0.5776    0.3208    0.3957    0.3525    0.3985
```
```
MVTecAD1 day du   (69,264 tok)
nguon: transfer_mvtec/log.txt
lenh : eval_transfer.py --data /workspace/mvtec_ad2
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.9843    0.9905    0.9703    0.9786    0.7579    0.7212    0.8851    0.8019    0.5481    0.5965    0.7115
```
```
MVTecAD1 1 cua so (   784 tok)
nguon: transfer_mvtec_fair/log.txt
lenh : eval_transfer.py --data /workspace/mvtec_ad2 --scales "1:28"
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.9944    0.9971    0.9841    0.9845    0.7378    0.6967    0.9246    0.7750    0.3561    0.4798    0.6955
```
```
VisA day du       (69,264 tok, bank 50k)
nguon: transfer_visa/log.txt
lenh : eval_transfer.py --data /workspace/visa_ad2
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.9797    0.9757    0.9499    0.9756    0.5565    0.5678    0.9570    0.8446    0.2914    0.3019    0.5598
```
```
VisA 1 cua so     (   784 tok, bank 50k)
nguon: transfer_visa_fair/log.txt
lenh : eval_transfer.py ... --scales "1:28"
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.9660    0.9660    0.9282    0.9873    0.4988    0.5176    0.9182    0.7053    0.2130    0.2209    0.5156
```
```
VisA 1 cua so    (   784 tok, bank 2k)
nguon: transfer_visa_fair2k/log.txt
lenh : eval_transfer.py ... --scales "1:28" --bank 2000
cat             I_AUROC      I_AP   I_F1max   P_AUROC      P_AP   P_F1max     AUPRO  AUPRO005     SegF1 SegF1_thr SegF1best
MEAN             0.9669    0.9694    0.9320    0.9831    0.4842    0.5109    0.8992    0.6890    0.3524    0.3438    0.5091
```

---
## 3. Backbone (diag55_fixed, AUPRO da sua)

Nguon: `diag55_fixed/log.txt`. Ba dong CNN o `diag55/` (chua sua AUPRO) — CHI dung cot SegF1.
```
backbone            can sheet_metal        vial      fabric      mean
  v3_base          0.0000      0.1727      0.7377      0.1128    0.2558
  v3_large         0.0029      0.3358      0.7592      0.1393    0.3093
```

---
## 4. Phuong sai seed (3 seed x 4 cat)
```
seed0 can        AUPRO005=0.2386 SegF1=0.0021
seed0 fabric     AUPRO005=0.7383 SegF1=0.8779
seed0 vial       AUPRO005=0.8167 SegF1=0.4150
seed0 walnuts    AUPRO005=0.4725 SegF1=0.7741
seed1 can        AUPRO005=0.2316 SegF1=0.0029
seed1 fabric     AUPRO005=0.7798 SegF1=0.8803
seed1 vial       AUPRO005=0.8111 SegF1=0.4305
seed1 walnuts    AUPRO005=0.5147 SegF1=0.7729
seed2 can        AUPRO005=0.2501 SegF1=0.0025
seed2 fabric     AUPRO005=0.7733 SegF1=0.8812
seed2 vial       AUPRO005=0.8088 SegF1=0.4181
seed2 walnuts    AUPRO005=0.5138 SegF1=0.7774
```

---
## 5. Chan doan co so (khong doi khi pipeline doi)

**diag61 — TRAN DOC LAI: probe oracle vs 1-NN**  (`diag61/log.txt`)
```
R1 (P@K probe-nn >= +0.05 -> LAN MO)  : +0.0351 -> khong
R2 (P@K probe-nn <  +0.02 -> LAN DONG): +0.0351 -> khong
R3 can P@K probe=0.0221 nn=0.0598 -> khong
R4 (proberes-probe >= +0.03)          : -0.0269 -> khong
R5 (maha-nn >= +0.02, KHONG NHAN)     : -0.0103 -> khong
```

**diag75 — quet 22 cau hinh tang/qkv**  (`diag75/log.txt`)
```
E1 tang don tot nhat h23 = 0.8432 vs prod8 0.7708 -> DAT (d=+0.0724)
E2 qkv tot nhat v23 = 0.8279 vs hidden tot nhat 0.8432 -> khong (d=-0.0153)
E3 can tot nhat = 0.8296 (>=0.85) -> khong
E4 tot nhat tong = 0.8432 vs prod8 0.7708 -> con lever (d=+0.0724)
E5 GUARD h23: probe 0.8432 (d=+0.0724) | nn 0.7910 vs nn prod8 0.8222 (d=-0.0312)
```

**diag77 — ep crop ve vuong vs giu ti le**  (`diag77/log.txt`)
```
N1 mean dP@K = +0.0243 (>=+0.02) -> DAT
N2 Spearman(interp, dP@K) = +0.761 (>=+0.5) -> DAT
N3 DOI CHUNG 4 cat 1.12x: mean|dP@K| = 0.0118 (<0.02) -> DAT
N4 native <= sq token o moi cat -> SAI
N5 mean dAUC = +0.0218
```

**diag78 — nhu tren, KHOP token**  (`diag78/log.txt`)
```
P1 DAO DAU tren 4 cat 2448x2048: native>sq_matched 3/4 -> DAT
P2 Spearman(interp_sqm-1, dP@K) = +0.330 (>=+0.4) -> khong
P3 mean dP@K = +0.0355 (>=+0.02) -> DAT
P4 token khop chinh xac moi cat -> DAT
```

**diag79 — muc tieu bank: k-center vs k-means vs PQ**  (`diag79/log.txt`)
```
R1 coreset 0.4463 vs kmeans 0.4220 (d=+0.0243), coreset thang 4/4 -> DAT
R2 chu ky: mean_q(km)<mean_q(cs) 4/4 VA sd_q(km)>sd_q(cs) 4/4 -> DAT
R3 pq tot nhat pq8 0.3844 vs coreset 0.4463 (d=-0.0619), thang 0/4 -> TRUOT
R4 coreset  bo nho=   10.2M so  truy van=0.088s/anh  mean_q=  32.23  sd_q=  4.06
R4 kmeans   bo nho=   10.2M so  truy van=0.083s/anh  mean_q=  22.19  sd_q=  7.01
R4 pq8      bo nho=   10.2M so  truy van=0.203s/anh  mean_q=  20.88  sd_q=  6.30
```


---
## 7. Ablation bank / n_train / tiling (`abl2/log.txt`, 4 cat, fp16)
```
===== ABL2 (mean tren 4 cat, test_public, fp16) =====
  config                       SegF1     AUPRO
  t2_ov2_n200_b50000          0.4613    0.5913
  t3_ov1_n200_b50000          0.0219    0.0566
  t3_ov2_n50_b10000           0.4719    0.5515
  t3_ov2_n50_b25000           0.4854    0.5712
  t3_ov2_n50_b50000           0.4680    0.5672
  t3_ov2_n100_b10000          0.4591    0.5662
  t3_ov2_n100_b25000          0.4678    0.5759
  t3_ov2_n100_b50000          0.4642    0.5803
  t3_ov2_n200_b10000          0.4717    0.5415
  t3_ov2_n200_b25000          0.4952    0.5767
  t3_ov2_n200_b50000          0.4697    0.5546
  t4_ov2_n200_b50000          0.4367    0.5341
```

Doc: overlap la tham so DUY NHAT quan trong (ov1 -> sap 0.0219).
bank va n_train gan nhu tro (bien thien 0.036 SegF1 = san nhieu seed).
t4 (49 cua so) THUA t3 (25) va t2 (9 cua so) co AUPRO tot nhat bang.

---
## 6. CON THIEU

- `[TBD-PRIV]` — AUPRO0.05 + SegF1 tren test_private va test_private_mixed. **Chi lay duoc tu server benchmark.mvtec.com.**
- ~~`[TBD-ABL2]`~~ XONG 2026-09-06, xem muc 7.
---
## 8. AUPRO cua hai nhanh doi BAN DO (`fill/ctx_aupro.txt`)

KHONG dua vao paper (da revert theo yeu cau 2026-09-09). Giu lai o day.
Map dung lai tu grid cache trong `fill/` -> chi doc HIEU SO, khong doc gia tri tuyet doi.

```
cat             full     -ctx  -guided   d(ctx)
can            23.46    21.99    23.24     1.47
fabric         84.02    70.85    91.90    13.18
fruit_jelly    54.53    47.59    59.14     6.93
rice           57.08    49.77    57.13     7.32
sheet_metal    62.77    46.70    63.70    16.07
vial           84.29    81.64    78.16     2.66
wallplugs      52.07    51.36    54.22     0.71
walnuts        49.94    54.02    57.37    -4.08
MEAN           58.52    52.99    60.61     5.53
```

Doc: scale ngu canh dang +5.5 AUPRO (va +7.6 SegF1) -> thanh phan DUY NHAT giup ca hai metric.
Guided filter dang -2.1 AUPRO (doi lay +1.0 SegF1) -> LO tren metric chinh cua benchmark,
thang 6/8 category khi BO no. Ban da nop van dang tra khoan lo nay.
