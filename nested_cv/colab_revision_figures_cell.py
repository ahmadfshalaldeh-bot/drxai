# === Revision figures and clinical-review images (run AFTER training is finished) ===
import os, glob, json, subprocess, zipfile, numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
WORK = '/content/drive/MyDrive/dr_nested'; OUT = f'{WORK}/revision_figures'; os.makedirs(OUT, exist_ok=True)
m = pd.read_csv('/content/ben512/eyepacs_manifest.csv')
MISSED = ["9608_right", "20855_right", "37813_left", "8743_right", "33906_right", "37117_right", "19663_left", "31442_right", "44247_left", "7992_left", "35766_right", "35199_right", "39353_right", "28743_left", "9608_left", "11807_left", "6096_left", "16802_left", "23906_right", "1196_right", "27773_right", "3192_left", "16374_right", "42428_left", "43105_right", "25120_right", "31202_left", "16025_right", "40259_left", "12279_right", "22959_right", "1196_left", "25120_left", "31735_right", "38039_right", "30728_left", "22959_left", "27773_left", "33679_left", "40341_right", "36502_right", "16374_left", "4674_left", "31497_left", "8363_left", "8723_left", "9590_right", "8723_right", "16969_left", "12279_left", "33840_right", "21746_left", "21746_right", "16412_right", "33252_right", "16969_right", "21825_right", "33287_right", "10125_left", "31202_right", "17631_right"]          # grade 3-4 images predicted non-referable by BOTH EfficientNet-B4 models
PDR6 = ["37813_left", "20855_right", "19663_left", "8743_right", "9608_right", "31442_right"]              # proliferative DR predicted grade 0 by both models (most confident)
G1 = ["36745_left", "18708_right", "19114_left", "7290_left", "25988_left", "34364_right"]                  # grade-1 images predicted grade 0 with highest confidence (cross-entropy model)
DETECTED = ["41714_left", "22930_right", "36336_left", "43141_left", "531_left", "11896_left", "24075_right", "22894_right", "3523_left", "12149_left", "43223_right", "13395_right", "28405_right", "4086_left", "43199_right", "531_right", "41445_left", "26553_left", "34690_right", "2916_left", "22379_right", "19748_left", "11546_left", "40223_left", "32868_right", "99_right", "18363_right", "36832_left", "7279_left", "5105_right", "8424_right", "27803_left", "12108_right", "24773_left", "31590_left", "27395_right", "39455_right", "15376_left", "15975_left", "23403_left", "35766_left", "14021_right", "24346_right", "30015_left", "15459_right", "36166_right", "19018_left", "11492_left", "2338_left", "15868_left", "4496_right", "14084_left", "2496_left", "1350_right", "352_right", "18046_left", "29346_right", "21788_right", "40994_left", "29018_right", "9863_right", "23604_left", "42022_right", "27489_left", "33906_left", "16936_right", "39134_right", "18819_right", "15631_right", "24472_right", "43141_right", "34673_right", "26772_right", "2862_left", "13387_left", "24232_right", "6687_right", "3307_left", "33460_right", "16046_right", "36166_left", "41903_right", "27597_left", "40819_right", "43839_right", "7982_left", "35955_right", "1420_left", "12000_left", "25650_right", "11211_right", "14109_right", "30869_left", "12014_left", "3444_right", "23957_right", "38407_right", "8424_left", "36502_left", "5105_left", "8749_left", "22778_right", "7026_right", "21373_left", "16633_right", "9697_left", "11031_left", "44165_right", "405_left", "14084_right", "3773_right", "3993_left", "37426_right", "12149_right", "20111_left", "23803_right", "13664_right", "25650_left", "30666_right", "35128_right", "37232_left", "16565_left", "18798_left", "39747_left", "25620_right", "14109_left", "17899_right", "39756_left", "37624_left", "4793_right", "31461_right", "10570_left", "40296_left", "7859_right", "6613_right", "35873_right", "38345_left", "8565_right", "3379_right", "4130_right", "43339_right", "14849_left", "21444_right", "39188_left", "33283_right", "16114_right", "15941_left", "7520_right", "15798_left", "163_right"]     # random sample of 150 grade 3-4 images correctly referred by the cross-entropy model
rng = np.random.default_rng(2026)
pick = [m[(m.label == g) & (m.orig_gray_sd > 30)].sample(1, random_state=2026).image_id.iloc[0] for g in range(5)]
need = set(pick + MISSED + PDR6 + G1 + DETECTED)
# download only the original (unprocessed) files that are needed
os.makedirs('/content/orig', exist_ok=True)
src = m.set_index('image_id').source_path.to_dict()
for i in sorted(need):
    rel = src[i].split('/content/raw/')[-1]
    dst = f'/content/orig/{os.path.basename(rel)}'
    if not os.path.exists(dst) and not os.path.exists(dst + '.zip'):
        subprocess.run(['kaggle', 'datasets', 'download', '-d', 'benjaminwarner/resized-2015-2019-blindness-detection-images', '-f', rel, '-p', '/content/orig', '-q'], check=False)
for z in glob.glob('/content/orig/*.zip'):
    zipfile.ZipFile(z).extractall('/content/orig'); os.remove(z)
def path(i): return next(iter(glob.glob(f'/content/orig/{i}.*')), None)
def read(i): return cv2.cvtColor(cv2.imread(path(i)), cv2.COLOR_BGR2RGB)
names = ['0, No DR', '1, Mild NPDR', '2, Moderate NPDR', '3, Severe NPDR', '4, Proliferative DR']
def panel(ids, titles, fn, ncol):
    nr = int(np.ceil(len(ids) / ncol)); fig, ax = plt.subplots(nr, ncol, figsize=(3.1 * ncol, 3.3 * nr), squeeze=False)
    for a in ax.ravel(): a.axis('off')
    for a, i, t in zip(ax.ravel(), ids, titles): a.imshow(read(i)); a.set_title(t, fontsize=9)
    plt.tight_layout(); plt.savefig(f'{OUT}/{fn}', dpi=300); plt.close()
panel(pick, [f'{i} | Grade {n}' for i, n in zip(pick, names)], 'figure3_one_image_per_grade.png', 5)
panel(G1, [f'{i} | reference 1, predicted 0' for i in G1], 'figureS1_grade1_errors.png', 3)
panel(PDR6, [f'{i} | reference 4, predicted 0' for i in PDR6], 'figureS2_missed_PDR.png', 3)
# objective image-quality measures: missed versus correctly referred severe/proliferative images
def q(i):
    g = cv2.cvtColor(cv2.imread(path(i)), cv2.COLOR_BGR2GRAY); mask = g > 10
    return dict(image_id=i, mean_brightness=float(g[mask].mean()), contrast_sd=float(g[mask].std()), sharpness_laplacian_var=float(cv2.Laplacian(g, cv2.CV_64F)[mask].var()))
Q = pd.DataFrame([q(i) | {'group': 'missed by both models'} for i in MISSED if path(i)] + [q(i) | {'group': 'correctly referred'} for i in DETECTED if path(i)])
Q.to_csv(f'{OUT}/quality_missed_vs_detected.csv', index=False)
print(Q.groupby('group')[['mean_brightness', 'contrast_sd', 'sharpness_laplacian_var']].describe().T.round(1))
with zipfile.ZipFile(f'{OUT}/missed_grade3-4_both_models_original_images.zip', 'w') as z:
    for i in MISSED:
        if path(i): z.write(path(i), os.path.basename(path(i)))
print('Saved to', OUT, os.listdir(OUT))
