# Wearable HAR dataset survey

A catalogue of public wearable human activity recognition datasets: body-worn inertial sensors (accelerometer,
gyroscope, magnetometer), sometimes with physiological or other signals. Datasets with a loader in
`har_datasets` are marked ✓ (`hd.list_datasets()` gives the current list).

Values are as stated by each dataset's authors or host, checked against the landing pages in December 2026.
"?" marks values that could not be confirmed. Licences are quoted as stated by the host; "not stated" means none
was found. Access: **open** is an anonymous download, **free login** needs a free account, **request** needs
approval from the authors. Datasets that are unavailable, ambient-only, video-only or pose-only are not listed.

**Setting:** L = lab / scripted, S = semi-naturalistic, F = free-living.

## Scripted / lab activities of daily living

| | dataset | authors, year | subjects | activities | modalities | placements | Hz | setting | access | licence |
|---|---|---|---|---|---|---|---|---|---|---|
| ✓ | [`uci_har`](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) | [Anguita 2013 / Reyes-Ortiz 2016](https://doi.org/10.1016/j.neucom.2015.07.085) | 30 | 12 | acc, gyro (phone) | waist | 50 | L | open (UCI) | CC BY 4.0 |
| ✓ | [`pamap2`](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) | [Reiss 2012](https://doi.org/10.1109/ISWC.2012.13) | 9 | 18 | 3 IMU (acc/gyro/mag), HR | wrist, chest, ankle | 100 | L | open (UCI) | CC BY 4.0 |
| ✓ | [`usc_had`](https://sipi.usc.edu/had/) | [Zhang 2012](https://doi.org/10.1145/2370216.2370438) | 14 | 12 | acc, gyro | hip | 100 | L | open | not stated |
| ✓ | [`mhealth`](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) | [Banos 2014](https://doi.org/10.1007/978-3-319-13105-4_14) | 10 | 12 | acc/gyro/mag, ECG | chest, wrist, ankle | 50 | L | open (UCI) | CC BY 4.0 |
| ✓ | [`dsads`](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) | [Altun 2010 / Barshan 2014](https://doi.org/10.1016/j.patcog.2010.04.019) | 8 | 19 | 5 IMU (acc/gyro/mag) | chest, wrists, knees | 25 | L | open (UCI) | CC BY 4.0 |
| ✓ | [`wisdm19`](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) | [Weiss 2019](https://doi.org/10.1109/ACCESS.2019.2940729) | 51 | 18 | acc, gyro (phone+watch) | pocket, wrist | 20 | L | open (UCI) | CC BY 4.0 |
|  | [`opportunity`](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition) | [Roggen 2010 / Chavarriaga 2013](https://doi.org/10.1109/INSS.2010.5573462) | 4 | 4 tracks (locomotion 4, gestures 17, ...) | 7 IMU + 12 acc + objects + ambient | whole body | 30 | L | open (UCI) | CC BY 4.0 |
|  | [`opportunity_plus_plus`](https://ieee-dataport.org/open-access/opportunity-multimodal-dataset-video-and-wearable-object-and-ambient-sensors-based-human) | [Ciliberto 2021](https://doi.org/10.3389/fcomp.2021.792065) | 4 | as Opportunity | Opportunity + video/skeleton | whole body | 30 | L | free login (IEEE DataPort) | CC BY 4.0 |
|  | [`skoda_mini_checkpoint`](http://har-dataset.org/doku.php?id=wiki:dataset) | [Stiefmeier 2008 / Zappi 2008](https://doi.org/10.1109/MPRV.2008.40) | 1 | 10 + null | 20 acc | both arms | ~98 | L | open (http only) | cite-only terms |
| ✓ | [`daphnet_fog`](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait) | [Bachlin 2010](https://doi.org/10.1109/TITB.2009.2036165) | 10 (PD) | freeze / no freeze | 3 acc | shank, thigh, trunk | 64 | L | open (UCI) | CC BY 4.0 |
|  | [`hmp_wrist_adl`](https://archive.ics.uci.edu/dataset/283/dataset+for+adl+recognition+with+wrist+worn+accelerometer) | [Bruno 2013](https://doi.org/10.1109/ICRA.2013.6630784) | 16 | 14 | acc (6-bit) | right wrist | 32 | L | open (UCI) | CC BY 4.0 (README stricter) |
|  | [`casale_chest_acc`](https://archive.ics.uci.edu/dataset/287/activity+recognition+from+single+chest+mounted+accelerometer) | [Casale 2012](https://doi.org/10.1007/s00779-011-0415-z) | 15 | 7 | acc | chest | 52 | L? | open via legacy UCI URL | CC BY 4.0 |
|  | [`puc_rio_body_postures`](https://archive.ics.uci.edu/dataset/250/wearable+computing+classification+of+body+postures+and+movements+puc+rio) | [Ugulino 2012](https://doi.org/10.1007/978-3-642-34459-6_6) | 4 | 5 | 4 acc | waist, thigh, ankle, arm | ? (8?) | L | Wayback only (UCI has sample) | CC BY 4.0 / BY-SA (inconsistent) |
|  | [`hasc_corpus`](http://hasc.jp/hc2010/HASC2010corpus/hasc2010corpus-en.html) | [Kawaguchi 2011](https://doi.org/10.1145/1959826.1959853) | 540 (2010) | 6 | acc (phones) | free | 10-100 | S | free login | not stated |
|  | [`actrectut`](https://github.com/andreas-bulling/ActRecTut) | [Bulling 2014](https://doi.org/10.1145/2499621) | 2 | 12 gestures / 6 walk | 3 IMU (acc, 2D gyro) | hand, forearm, upper arm | 32 | L | open (GitHub/Codeberg) | GPL-3.0 |
|  | [`wetlab`](https://ubi29.informatik.uni-siegen.de/usi/data_wetlab.html) | [Scholl 2015](https://doi.org/10.1145/2750858.2807547) | 22 | 9 actions | acc (+ video) | wrist | 50 | S | open (14.6 GB zip) | non-commercial disclaimer |
|  | [`lara`](https://zenodo.org/records/5761276) | [Niemann 2020](https://doi.org/10.3390/s20154083) | 14 (v1) / 16 (v2) | 8 + 19 attributes | IMU sets + mocap | limbs, chest, waist | 100 (IMU) | L | open (Zenodo) | CC BY-NC 4.0 |
| ✓ | [`sphere_challenge`](https://data.bris.ac.uk/data/dataset/8gccwpx47rav19vk8x4xapcog) | [Twomey 2016](https://arxiv.org/abs/1603.00797) | 10 (sequences) | 20 | wrist acc + RSSI + video feats + PIR | wrist (+ ambient) | 20 | L (real house) | open (data.bris) | Non-Commercial Govt Licence |
|  | [`wisdm_v1_1`](https://www.cis.fordham.edu/wisdm/dataset.php) | [Kwapisz 2010](https://doi.org/10.1145/1964897.1964918) | 36 IDs (paper 29) | 6 | acc (phone) | pocket | 20 | L | open | not stated |
| ✓ | [`hhar`](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition) | [Stisen 2015](https://doi.org/10.1145/2809695.2809718) | 9 | 6 | acc, gyro (8 phones, 4 watches) | waist/body, wrist | device max (varies) | L | open (UCI) | CC BY 4.0 |
|  | [`realworld_har_2016`](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/) | [Sztyler 2016](https://doi.org/10.1109/PERCOM.2016.7456521) | 15 | 8 | acc, gyro, mag, GPS, light, mic | 7 sites (chest, forearm, head, shin, thigh, upper arm, waist) | 50 | S | open (3.7 GB, http) | not stated |
|  | [`shoaib_2014`](https://www.utwente.nl/en/eemcs/ps/research/dataset/) | [Shoaib 2014](https://doi.org/10.3390/s140610146) | 10 | 8 (paper says 7) | acc, gyro, mag (phones) | 2 pockets, belt, upper arm, wrist | 50 | L | open (RAR) | research use w/ acknowledgement |
|  | [`shoaib_2016_complex`](https://www.utwente.nl/en/eemcs/ps/research/dataset/) | [Shoaib 2016](https://doi.org/10.3390/s16040426) | 10 | 13 | acc, gyro (phones) | pocket, wrist | 50 | L | open (RAR) | research use w/ acknowledgement |
|  | [`motionsense`](https://github.com/mmalekzadeh/motion-sense) | [Malekzadeh 2018/2019](https://doi.org/10.1145/3302505.3310068) | 24 | 6 | iPhone acc, gyro, attitude | front pocket | 50 | S | open (GitHub) | MIT (Kaggle: ODbL) |
| ✓ | [`ku_har`](https://data.mendeley.com/datasets/45f952y38r/5) | [Sikder 2021](https://doi.org/10.1016/j.patrec.2021.02.024) | 90 | 18 | acc, gyro (phone) | waist bag | 100 | L | open (Mendeley) | CC BY 4.0 |
|  | [`unimib_shar`](http://www.sal.disco.unimib.it/technologies/unimib-shar/) | [Micucci 2017](https://doi.org/10.3390/app7101101) | 30 | 17 (9 ADL + 8 falls) | acc (phone) | trouser pocket | 50 | L | open (Dropbox) | not stated |
|  | [`uci_har_aal`](https://archive.ics.uci.edu/dataset/364/smartphone+dataset+for+human+activity+recognition+har+in+ambient+assisted+living+aal) | Davis 2016 | 30 | 6 | acc, gyro (phone) | waist | 50 | L | open (UCI) | CC BY 4.0 |
|  | [`uca_ehar`](https://zenodo.org/records/5659336) | [Novac 2022](https://doi.org/10.3390/app12083849) | 20 | 8 + 4 transitions | acc, gyro, baro (glasses) | head | 26 | L | open (Zenodo) | CC BY 4.0 |
| ✓ | [`gotov`](https://doi.org/10.4121/12716081) | [Paraschiakos 2020](https://doi.org/10.1007/s11257-020-09268-2) | 35 (older) | 16 | 3 GENEActiv acc + Equivital + calorimetry | wrist, ankle, chest | 83-88 | S | open (4TU) | CC BY-NC-SA 4.0 |
|  | [`uci_older_batteryless`](https://archive.ics.uci.edu/dataset/427/activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor) | [Torres 2013](https://doi.org/10.3390/s16040546) | 14 (66-86 y) | 4 | RFID acc tag | sternum | irregular | L | open (UCI) | CC BY 4.0 |
|  | [`hugadb`](https://github.com/romanchereshnev/HuGaDB) | [Chereshnev 2017](https://doi.org/10.1007/978-3-319-73013-4_12) | 18 | 12 | 6 IMU (acc, gyro) + 2 EMG | feet, shins, thighs | ~56 | L | open (GitHub LFS) | not stated |
|  | [`w_har`](https://github.com/gmbhat/human-activity-recognition) | [Bhat 2020](https://doi.org/10.3390/s20185356) | 22 | 7 | IMU + stretch sensor | ankle, knee | 250 / 25 | L | open (GitHub LFS) | GPL-3.0 |
|  | [`tnda_har`](https://ieee-dataport.org/node/4169) | Yan 2021 | 23 or 50 (inconsistent) | 8 | acc, gyro, mag x3 | wrist, ankle, back | ? | L | free login (IEEE DataPort) | CC BY 4.0 |
|  | [`flaap`](https://data.mendeley.com/datasets/bdng756rgw/1) | [Kumar 2022](https://doi.org/10.1016/j.procs.2022.10.208) | 8 | 10 | acc, gyro (phone) | waist | 100 | L | open (Mendeley) | CC BY 4.0 |
| ✓ | [`vtt_coniot`](https://zenodo.org/records/4683703) | [Mäkelä 2021](https://doi.org/10.3390/su14010220) | 13 | 16 | 3 IMU (acc/gyro/mag/baro) | hip/pocket, back, hand | ~100 | L (mock site) | open (Zenodo) | CC BY 4.0 |
|  | [`ju_imu`](https://github.com/youngminoh7/JU-IMU) | [Oh 2023](https://doi.org/10.3390/s24010210) | 44 (15 stroke) | 14 ROM + 56 ADL | 5 IMU (acc/gyro/mag) | wrists, upper arms, trunk | ~80 | L | open (Google Drive) | CC BY-NC-ND 4.0 |
|  | [`alameda_stroke_bracelet`](https://zenodo.org/records/10785286) | Sorici 2024 | 11 (stroke) | 14 | acc | wrist | 50 (inferred) | L (clinical) | open (Zenodo) | CC BY 4.0 |
|  | [`daliac`](https://www.mad.tf.fau.de/research/activitynet/daliac-daily-life-activities/) | [Leutheuser 2013](https://doi.org/10.1371/journal.pone.0075196) | 19 | 13 | 4 x acc + gyro (Shimmer) | hip, chest, wrist, ankle | 204.8 | L | on request (unverified) | not stated |
|  | [`vidimu`](https://doi.org/10.5281/zenodo.7681316) | [Martínez-Zarzuela 2023](https://doi.org/10.1038/s41597-023-02554-9) | 54 (16 with IMU) | 13 | 5 IMU (quaternions) + video | upper or lower limbs | 50 | L | open (Zenodo) | CC BY 4.0 |
|  | [`openpack`](https://open-pack.github.io/) | [Yoshimura 2024](https://doi.org/10.1109/PerCom59722.2024.10494448) | 16 | 10 ops + 16 actions | 4 IMU + 2 E4 (BVP, EDA) | wrists, upper arms | 30 | L | open (Zenodo) | CC BY-NC-SA 4.0 |
|  | [`feng_imu_layout_2026`](https://doi.org/10.6084/m9.figshare.30234940) | [Feng 2026](https://doi.org/10.1038/s41597-026-06710-9) | 30 (figshare: 25) | 12 + 4 intensities | 17 IMU (acc, gyro, quat) | full body | 60 | L | open (figshare) | CC BY 4.0 vs NC (conflict) |
|  | [`strokerehab`](https://simtk.org/projects/primseq) | [Kaku 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/0b11fce9fb449c4171dbec167bf63e12-Paper-Datasets_and_Benchmarks.pdf) | 51 stroke + 20 ctrl | 5 primitives (9 ADLs) | 9 IMU + joint angles | upper body | 100 | L (clinical) | SimTK account (unverified) | custom |
|  | [`nurse_care_2019_carecom`](https://ieee-dataport.org/competitions/nurse-care-activity-recognition-challenge) | [Lago 2019](https://doi.org/10.1145/3341162.3345577) | 8 | 7 | acc + mocap + location | ? | ? | L | approved competition login | not stated |
|  | [`nurse_care_2020_lab_field`](https://ieee-dataport.org/open-access/nurse-care-activities-datasets-laboratory-and-real-field) | Inoue 2020 | ? | 12 | acc | ? (right arm?) | ? | L + F | free login (IEEE DataPort) | CC BY 4.0 |
|  | [`daghar`](https://zenodo.org/records/11992126) | [Napoli 2024](https://doi.org/10.1038/s41597-024-03951-4) | 210 (sum of 5 sources) | 6 shared | acc, gyro (phones) | waist, pocket, thigh | 20 (std) / native | L | open (Zenodo) | CC BY 4.0 |
|  | [`domino`](https://doi.org/10.13130/RD_UNIMI/QECFKA) | [Arrotta 2023](https://doi.org/10.1109/MDM58254.2023.00063) | 25 | 14 | phone + watch IMU + context | wrist, front pocket | ? | S | open (UNIMI Dataverse) | CC0 1.0 |
| ✓ | [`ntnu_har_children`](https://doi.org/10.18710/EPCXCC) | [Tørring 2024](https://doi.org/10.1371/journal.pone.0308853) | 79 children (16 CP) | 13 | 2 AX3 acc | thigh, lower back | 100/200 | S | open (DataverseNO) | CC0 1.0 |
|  | [`ppg_dalia`](https://archive.ics.uci.edu/dataset/495/ppg+dalia) | [Reiss 2019](https://doi.org/10.3390/s19143079) | 15 | 8 | chest acc/ECG/resp + wrist acc/PPG/EDA/temp | chest, wrist | 700 / 32-64 | S | open (UCI, 2.7 GB) | CC BY 4.0 |

## Free-living and large-scale

| | dataset | authors, year | subjects | activities | modalities | placements | Hz | setting | access | licence |
|---|---|---|---|---|---|---|---|---|---|---|
| ✓ | [`harth`](https://archive.ics.uci.edu/dataset/779/harth) | [Logacjov 2021](https://doi.org/10.3390/s21237853) | 22 | 12 | 2 AX3 acc | lower back, thigh | 50 | F | open (UCI) | CC BY 4.0 |
| ✓ | [`har70plus`](https://archive.ics.uci.edu/dataset/780/har70) | [Ustad 2023](https://doi.org/10.3390/s23052368) | 18 (70-95 y) | 7 | 2 AX3 acc | lower back, thigh | 50 | S | open (UCI) | CC BY 4.0 |
|  | [`capture24`](https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001) | [Chan Chang 2021](https://doi.org/10.1038/s41597-024-03960-3) | 151 | 206 CPA codes -> 4-10 class schemes | AX3 acc | dominant wrist | 100 | F (24 h) | open (ORA, 6.9 GB) | CC BY 4.0 |
|  | [`extrasensory`](http://extrasensory.ucsd.edu/) | [Vaizman 2017](https://doi.org/10.1109/MPRV.2017.3971131) | 60 | 51 context labels (7 main) | phone acc/gyro/mag/etc + watch acc | own phone (any) + wrist | 40 / 25 | F | open (http) | none (cite) |
|  | [`shl`](http://www.shl-dataset.org/download/) | [Gjoreski 2018](https://doi.org/10.1109/ACCESS.2018.2858933) | 3 | 8 transport modes | phone IMU + many sensors | hand, torso, hips, bag | 100 | F | open (http, huge) | non-profit research (site) vs CC BY 4.0 (DataPort) |
|  | [`shl_challenge`](http://www.shl-dataset.org/challenges/) | [SHL team 2018](https://doi.org/10.1109/ACCESS.2018.2858933) | 3 | 8 | phone IMU (varies by year) | varies | 100 | F | partly dead links | as SHL |
|  | [`oxwalk`](https://ora.ox.ac.uk/objects/uuid:19d3cb34-e2b3-4177-91b6-1bad0e0163e7) | [Small 2022](https://doi.org/10.1249/MSS.0000000000003478) | 39 | steps (events) | 4 AX3 acc | wrist, hip | 100 & 25 | F | open (ORA) | CC BY 4.0 |
|  | [`paaws`](https://www.paawsstudy.org/data.html) | [Potter 2025](https://doi.org/10.1145/3770639) | 252 SimFL+Lab; FL subset | 38 activities + 8 postures (unverified) | up to 21 ActiGraph (acc, IMU) + HR + phone | wrists, waist, thighs, ankles | 80 / 100 | S + F | throttled repo (HTTP 403) | custom (free, no redistribution) |
|  | [`wisdm_actitracker_v2`](https://www.cis.fordham.edu/wisdm/dataset.php) | [Lockhart 2011](https://doi.org/10.1145/2003653.2003656) | 563 in demographics | 6 | acc (phone) | ? (own phone) | ~20 | F | open (484 MB) | not stated |
|  | [`real_life_har`](https://data.mendeley.com/datasets/3xm88g6m6d/2) | [Garcia-Gonzalez 2020](https://doi.org/10.3390/s20082200) | 19 | 4 | acc, gyro, mag, GPS (phone) | free | variable | F | open (Mendeley) | CC BY 4.0 |
|  | [`ocdetect`](https://zenodo.org/records/13924901) | [Burchard 2026](https://doi.org/10.1038/s41597-026-06698-2) | 22 (OCD) | handwashing vs null | watch acc, gyro | wrist | 50 | F (28 days) | open (Zenodo, 31.6 GB) | CC BY 4.0 |
|  | [`clemson_all_day`](https://cecas.clemson.edu/~ahoover/allday/) | [Sharma 2020](https://doi.org/10.1145/3407623) | 351 | eating vs not | acc, gyro, mag | dominant wrist | 15 (processed) | F (all day) | open | not stated |
|  | [`mobilise_d_tvs`](https://zenodo.org/records/15861907) | [Mazzà 2021](https://doi.org/10.1136/bmjopen-2021-050785) | 108 (6 clinical cohorts) | gait tests + 2.5 h free-living | IMU (acc, gyro) + INDIP | lower back, wrist | ? | L + F | open (Zenodo, ~58 GB) | CC BY-NC-ND 4.0 |
|  | [`pd_biostamprc21`](https://ieee-dataport.org/open-access/pd-biostamprc21-parkinsons-disease-accelerometry-dataset-five-wearable-sensor-study-0) | [Adams 2021](https://doi.org/10.1038/s41531-021-00248-w) | 34 (17 PD) | clinic task intervals only | acc (BioStamp) | chest, thighs, forearms | 31.25 | L + F | free login (IEEE DataPort) | CC BY 4.0 |
|  | [`nfi_fared`](https://huggingface.co/datasets/NetherlandsForensicInstitute/NFI_FARED_IMU) | [McCarthy 2025](https://doi.org/10.1145/3770681) | 14 (11 equiv.) | 19 | 2 IMU (acc, gyro, baro) | lower back, wrist | 100 | mixed L + F | open (Hugging Face) | not stated |
|  | [`harmes`](https://zenodo.org/records/23416820) | [Burchard 2026](https://doi.org/10.48550/arXiv.2605.02596) | 20 | 15 ADLs + free-form | 2 IMU + env + audio | both wrists | 50 (preproc.) | S (own homes) | open (Zenodo) | CC BY 4.0 |

## Sports and exercise

| | dataset | authors, year | subjects | activities | modalities | placements | Hz | setting | access | licence |
|---|---|---|---|---|---|---|---|---|---|---|
| ✓ | [`realdisp`](https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset) | [Banos 2012](https://doi.org/10.1145/2370216.2370437) | 17 | 33 | 9 IMU (acc/gyro/mag) | limbs, back | 50 | L | open (UCI) | CC BY 4.0 |
| ✓ | [`hang_time_har`](https://zenodo.org/records/7920485) | [Hoelzemann 2023](https://doi.org/10.3390/s23135879) | 24 | multi-layer (locomotion 4, basketball 6, ...) | acc (watch) | wrist | 50 | S | open (Zenodo) | CC BY 4.0 |
|  | [`recgym`](https://archive.ics.uci.edu/dataset/1128/recgym:+gym+workouts+dataset+with+imu+and+capacitance+sensor) | [Bian 2025](https://arxiv.org/abs/2503.06311) | 10 | 11 + null | IMU + body capacitance | wrist, pocket, calf | 20 | S | open (UCI) | CC BY 4.0 |
|  | [`mm_fit`](https://mmfit.github.io/) | [Strömbäck 2020](https://doi.org/10.1145/3432701) | 10 | 10 exercises | acc/gyro (watches, phones, earbud), HR, RGB-D pose | wrists, ear, pockets | 90-500 | L | open (S3, 1.7 GB) | not stated |
|  | [`wear`](https://mariusbock.github.io/wear/) | [Bock 2024](https://doi.org/10.1145/3699776) | 22 | 18 + null | 4 watch acc + egocentric video | both wrists, both ankles | 50 | S | open (Siegen) | CC BY-NC-SA 4.0 |
| ✓ | [`mex`](https://archive.ics.uci.edu/dataset/500/mex) | [Wijekoon 2019](https://arxiv.org/abs/1908.08992) | 30 | 7 physio exercises | 2 AX3 acc + pressure mat + depth | wrist, thigh | 100 | L | open (UCI) | CC BY 4.0 |
|  | [`recofit`](https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors) | [Morris 2014](https://doi.org/10.1145/2556288.2557116) | 114 or >200 (conflict) | many gym exercises | acc, gyro | forearm | 50 | S | open (GitHub LFS, 1.6 GB) | repo licence |
|  | [`myogym`](http://www.oulu.fi/bisg/node/40364) | [Koskimäki 2017](https://doi.org/10.1145/3123024.3124400) | 10 | 30 + null | acc, gyro, 8-ch EMG (Myo) | right forearm | 50 | L | official dead; unofficial mirror | not stated |
|  | [`weight_lifting_exercises`](https://archive.ics.uci.edu/dataset/273/weight+lifting+exercises+monitored+with+inertial+measurement+units) | [Velloso 2013](https://doi.org/10.1145/2459236.2459256) | 6 | 5 execution classes | 4 9-DoF IMU | glove, arm, belt, dumbbell | 45 | L | open (UCI) | CC BY 4.0 |
|  | [`swimming_smartwatch`](https://github.com/brunnergino/swimming-recognition-lap-counting) | [Brunner 2019](https://doi.org/10.1145/3341163.3347719) | 40 | 6 (styles, turn, rest) | watch acc, gyro, mag, pressure, light | wrist | 30 | S | open (GitHub) | not stated |
|  | [`multisense_badminton`](https://springernature.figshare.com/collections/MultiSenseBadminton_Wearable_Sensor_Based_Biomechanical_Dataset_for_Evaluation_of_Badminton_Performance/6725706/1) | [Seong 2024](https://doi.org/10.1038/s41597-024-03144-z) | 25 | 2 strokes (+ quality) | IMU suit, EMG, insoles, eye tracking | full body | ? | L | open (figshare, 67.5 GB) | CC0 |
|  | [`badminsense`](https://github.com/taizhouchen/BadminSense_Dataset) | [Chen 2026](https://doi.org/10.1145/3772318.3790998) | ? | 4 strokes | watch IMU + audio | wrist | 100 | L | open (Google Drive, 14 GB) | CC BY-NC-ND 4.0 |
|  | [`ski_turn_detection`](https://github.com/SkiUserAnonymous/SkiTurnDetection/tree/main/data) | [Robak 2025](https://doi.org/10.1007/978-3-031-97567-7_8) | 11 | turn events | phone IMU | calf/leg | ~10 | F | open (GitHub) | not stated |

## Falls

| | dataset | authors, year | subjects | activities | modalities | placements | Hz | setting | access | licence |
|---|---|---|---|---|---|---|---|---|---|---|
|  | [`sisfall`](http://sistemic.udea.edu.co/en/investigacion/proyectos/english-falls/) | [Sucerquia 2017](https://doi.org/10.3390/s17010198) | 38 (15 older) | 34 (19 ADL + 15 falls) | 2 acc + gyro | waist | 200 | L | official dead; Zenodo mirror | CC BY 4.0 |
|  | [`mobifall`](https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/) | [Vavoulas 2014](https://doi.org/10.4018/ijmstr.2014010103) | 24 | 13 (9 ADL + 4 falls) | acc, gyro, orient. (phone) | pocket | ~87-100 | L | on request (agreement) | custom NC |
|  | [`mobiact`](https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/) | [Vavoulas 2016](https://doi.org/10.5220/0005792401430151) | 66 (v2) | 16 + scenarios | acc, gyro, orient. (phone) | pocket | ~87-100 | L | on request (agreement) | custom NC |
|  | [`umafall`](https://figshare.com/articles/dataset/UMA_ADL_FALL_Dataset_zip/4214283) | [Casilari 2017](https://doi.org/10.1016/j.procs.2017.06.110) | 19 | 11 (8 ADL + 3 falls) | 4 SensorTag IMU + phone acc | ankle, chest, waist, wrist, pocket | 20 / ~100 | L | open (figshare) | not stated |
|  | [`up_fall`](https://sites.google.com/up.edu.mx/har-up/) | [Martinez-Villasenor 2019](https://doi.org/10.3390/s19091988) | 17 | 11 (6 ADL + 5 falls) | 5 IMU + EEG + ambient + cameras | wrist, neck, pocket, waist, ankle | ~18.4 | L | open (Google Drive) | not stated |
|  | [`kfall`](https://sites.google.com/view/kfalldataset) | [Yu 2021](https://doi.org/10.3389/fnagi.2021.692865) | 32 | 36 (21 ADL + 15 falls) | 9-axis IMU | lower back | 100 | L | registration form | All rights reserved |
|  | [`fallalld`](https://ieee-dataport.org/open-access/fallalld-comprehensive-dataset-human-falls-and-activities-daily-living) | [Saleh 2021](https://doi.org/10.1109/JSEN.2020.3018335) | 15 | 35 falls + 44 ADLs | 3 IMU + barometer | waist, wrist, neck | 238 | L | free login (IEEE DataPort) | CC BY 4.0 |
|  | [`erciyes_simulated_falls`](https://archive.ics.uci.edu/dataset/455/simulated+falls+and+daily+living+activities+data+set) | [Ozdemir 2014](https://doi.org/10.3390/s140610691) | 17 (paper: 14) | 36 (20 falls + 16 ADL) | 6 Xsens IMU | head, chest, waist, wrist, thigh, ankle | 25 | L | open (UCI, RAR) | CC BY 4.0 |
|  | [`farseeing`](https://farseeingresearch.eu/) | [Klenk 2016](https://doi.org/10.1186/s11556-016-0168-9) | 94 fallers (older) | real falls (208) | acc (+gyro/mag) | lower back, thigh | 100 / 20 | F | on request | not stated |
|  | [`smartfall`](https://userweb.cs.txstate.edu/~hn12/data/SmartFallDataSet/) | [Mauldin 2018](https://doi.org/10.3390/s18103363) | 7 (+?) | fall / not fall | acc (watch) | wrist | 31.25 | L | HTTP 403 (bot block?) | not stated |
|  | [`cgu_bes`](https://figshare.com/articles/dataset/CGU-BES_Dataset_for_Fall_and_Activity_of_Daily_Life/7016306) | [Chan 2018](https://doi.org/10.6084/m9.figshare.7016306.v1) | 15 | 12 (4 falls + 8 ADL) | acc, gyro | chest | 200 | L | open (figshare) | not stated |
|  | [`weda_fall`](https://github.com/joaojtmarques/WEDA-FALL) | [Marques 2023](https://doi.org/10.3390/s23031146) | 25 (11 aged 77-95) | 19 (8 falls + 11 ADL) | watch acc, gyro, orientation | wrist | 50 | L | open (GitHub) | ODC-By 1.0 |

## Multi-modal and egocentric (with IMU)

| | dataset | authors, year | subjects | activities | modalities | placements | Hz | setting | access | licence |
|---|---|---|---|---|---|---|---|---|---|---|
|  | [`utd_mhad`](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html) | [Chen 2015](https://doi.org/10.1109/ICIP.2015.7350781) | 8 | 27 | acc, gyro + Kinect | right wrist or thigh | 50 | L | open | not stated |
|  | [`cmu_mmac`](http://kitchen.cs.cmu.edu/main.php) | De la Torre 2008 | 18 or 39 (conflict) | 5 recipes | IMUs, eWatch, BodyMedia + video, mocap | waist, wrists, ankles (+ others) | 125 (3DM-GX1) | L (kitchen) | open (http) | free for research |
|  | [`mmact`](https://mmact19.github.io/2019/) | [Kong 2019](https://doi.org/10.1109/ICCV.2019.00875) | 20 or 40 (conflict) | 37 | phone acc/gyro/orient. + watch acc + video | pocket, wrist | 100/50 | S | request form | academic only |
|  | [`ego4d_imu`](https://ego4d-data.org/docs/data/imu/) | [Grauman 2022](https://doi.org/10.1109/CVPR52688.2022.01842) | 923 (overall) | none for IMU (narrations) | head-camera acc, gyro | head | ~200 (unverified) | F | licence + approval | Ego4D licence |
|  | [`ego_exo4d`](https://ego-exo4d-data.org/) | [Grauman 2024](https://doi.org/10.1109/CVPR52733.2024.01834) | 740+ | 43 activities / keysteps | Aria IMUs, mag, baro + video | head | 800 / 1000 | S | licence + approval | Ego-Exo4D licence |
|  | [`nymeria`](https://www.projectaria.com/datasets/nymeria/) | [Ma 2024](https://doi.org/10.1007/978-3-031-72691-0_25) | 264 | 20 scenarios + narrations | XSens suit (17 IMU) + Aria + wristbands | full body, head, wrists | 1000 / 240 | S | email + click-through | CC BY-NC 4.0 |
|  | [`uestc_mmea_cl`](https://ivipclab.github.io/publication_uestc-mmea-cl/mmea-cl/) | [Xu 2023](https://doi.org/10.1109/TMM.2023.3295899) | 10 | 32 | glasses acc, gyro + video | head | 25 | S | Baidu Pan | academic / NC |
|  | [`epic_kitchens_100`](https://epic-kitchens.github.io/2025) | [Damen 2022](https://doi.org/10.1007/s11263-021-01531-2) | ? (45 kitchens) | 97 verbs / 300 nouns | GoPro acc, gyro (extension only) | head | ? | F | open (740 GB) | CC BY-NC 4.0 |
|  | [`movi`](https://www.biomotionlab.ca/movi/) | [Ghorbani 2021](https://doi.org/10.1371/journal.pone.0253157) | 90 | 21 | 17 IMU suit + mocap + video | full body | 120 | L | Dataverse account + request | custom NC |
|  | [`holoassist`](https://holoassist.github.io/) | [Wang 2023](https://doi.org/10.1109/ICCV51070.2023.01854) | 222 | 20 tasks, fine-grained actions | HoloLens 2 IMU + video, gaze, hands | head | ? | S | open (Azure blob) | CDLA-Permissive-2.0 |

## Surveys and collections consulted

DOIs were checked through Crossref or doi.org.

- Demrozi et al. 2020. Human activity recognition using inertial, physiological and environmental sensors: a comprehensive survey. IEEE Access. https://doi.org/10.1109/ACCESS.2020.3037715
- Wang et al. 2019. Deep learning for sensor-based activity recognition: a survey. Pattern Recognition Letters. https://doi.org/10.1016/j.patrec.2018.02.010
- Chen et al. 2021. Deep learning for sensor-based human activity recognition: overview, challenges and opportunities. ACM Computing Surveys. https://doi.org/10.1145/3447744
- Bock et al. 2022. Investigating (re)current state-of-the-art in human activity recognition datasets. Frontiers in Computer Science. https://doi.org/10.3389/fcomp.2022.924954
- Plötz 2023. If only we had more data!: sensor-based human activity recognition in challenging scenarios. PerCom Workshops. https://doi.org/10.1109/PerComWorkshops56833.2023.10150267
- Yuan et al. 2024. Self-supervised learning for human activity recognition using 700,000 person-days of wearable data. npj Digital Medicine. https://doi.org/10.1038/s41746-024-01062-3
- Haresamudram et al. 2022. Assessing the state of self-supervised human activity recognition using wearables. IMWUT. https://doi.org/10.1145/3550299
- Xu et al. 2021. LIMU-BERT. SenSys. https://doi.org/10.1145/3485730.3485937
- Hong et al. 2024. CrossHAR. IMWUT. https://doi.org/10.1145/3659597
- Napoli et al. 2024. A benchmark for domain adaptation and generalization in smartphone-based human activity recognition (DAGHAR). Scientific Data. https://doi.org/10.1038/s41597-024-03951-4 (data: https://zenodo.org/records/11992126)
- Casilari et al. 2017. Analysis of public datasets for wearable fall detection systems. Sensors (Europe PMC PMC5539544). Used to cross-check the fall datasets.
- Towards generalizable human activity recognition: a survey. arXiv:2508.12213. https://arxiv.org/abs/2508.12213
- Past, present, and future of sensor-based human activity recognition using wearables. arXiv:2411.14452. https://arxiv.org/abs/2411.14452
- WHAR datasets library. arXiv:2508.16604. https://arxiv.org/abs/2508.16604
- Awesome-lists:
  - https://github.com/rh20624/Awesome-IMU-Sensing (the most productive source for 2024-2026 datasets)
  - https://github.com/haoranD/Awesome-Human-Activity-Recognition
  - https://github.com/jindongwang/activityrecognition
- Mentioned but not checked in this review: UniMTS (arXiv 2410.19818), IMU2CLIP (arXiv 2210.14395) and SensorLM (arXiv 2506.09108). They mainly reuse the datasets listed above, or proprietary data.
