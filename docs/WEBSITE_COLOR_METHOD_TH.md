# M4 สำหรับวิเคราะห์สีเสื้อผ้าใน Body Extraction Human

สถานะตรวจวันที่ 1 ธันวาคม 2569 (Asia/Bangkok): เว็บใช้งาน M4 Category LAB Prototypes (`m4_lab`) บน CPU สำหรับงานเสื้อผ้าใหม่แล้ว เอกสารนี้อธิบายการนำวิธีจากงานเปรียบเทียบไปใช้ในเว็บ ไม่ใช่ผลทดสอบความแม่นยำสีชุดใหม่

## ขอบเขตของ repo และ API

| ส่วน | วิธีที่ใช้ | ข้อกำหนด |
|---|---|---|
| เว็บ Body Extraction Human | `M4_CATEGORY_LAB_PROTOTYPES_v1` | ใช้ adapter ใน repo เว็บ รับ RGB pixels และกลุ่ม UPPER/LOWER |
| วิธีที่เลือกตาม Accuracy ในงานเปรียบเทียบ | `T4_MLP_62_64_32_12_v1` | รับ descriptor 62 มิติ รวม native garment category one-hot |
| ไลบรารีและ `api/server.py` ใน repo นี้ | `prototype_rules_v2` | ค่าเริ่มต้นเดิม ไม่เปลี่ยนเป็น M4 ตามเว็บอัตโนมัติ |

M4 ของเว็บไม่ได้ถูกเพิ่มเป็นค่าเริ่มต้นของ standalone API และไม่มี endpoint M4 ใหม่ในไลบรารีนี้ การเรียก `/api/v1/extract-color` ของบริการสีแยกจึงไม่เท่ากับเรียก pipeline ของเว็บ ส่วนเว็บใช้ Worker เรียก color host ภายในเครื่อง; การอัปโหลด วิเคราะห์ บันทึกและค้นหาเป็นหน้าที่ของ repo เว็บ

ดู [source เว็บที่ตรวจ](https://github.com/folklazy/Body-Extraction-Human-WebApp/tree/7871d67537a15add9eb2634938dddc086867e8b1) และ [สัญญาสีปัจจุบันของเว็บ](https://github.com/folklazy/Body-Extraction-Human-WebApp/blob/main/docs/IMPLEMENTATION.md#garment-and-color-contract) ลิงก์ source ตรึง revision ที่ตรวจ ส่วนลิงก์คู่มืออ่านเอกสารปัจจุบันบน main การอ่าน repo เว็บอาจต้องมีสิทธิ์ เอกสารและตัวเลขในหน้านี้อ่านได้โดยไม่ต้องมีไฟล์ภาพส่วนตัว

## Pipeline และพิกเซลที่ใช้

```mermaid
flowchart LR
    A[Original RGB frame] --> Y[YOLO26x-Seg]
    Y --> C[RGB person crops]
    C --> P[QANet native CIHP20]
    Y --> O[Map-back and detector-mask ownership]
    P --> O
    A --> R[Original garment RGB pixels]
    O --> R
    R --> L[CIELAB clusters]
    G[UPPER or LOWER] --> M[M4 prototypes and Multicolor rule]
    L --> M
    L --> S[Observed RGB/HEX and pixel fractions]
    M --> D[Saved result]
    S --> D
```

YOLO และ QANet ใช้ GPU ตาม configuration ของเว็บ ส่วน M4 และ observed palette ใช้ CPU Input ของ parser ยังเป็น RGB crop; detector mask ใช้จัดเจ้าของผลหลัง parsing ไม่ใช่สี overlay หรือ mask ที่ใช้ระบายพื้นหลัง crop ก่อน parser

กลุ่มส่วนบนรวม native CIHP IDs **5 UpperClothes + 7 Coat** ส่วนล่างรวม **9 Pants + 12 Skirt** ต่อบุคคล ใช้ pixels จากภาพต้นฉบับบนพิกัดที่คืนกลับแล้ว ไม่ใช้ Color GT ช่วยสร้างหรือเลือกคำตอบของไฟล์อัปโหลด และไม่แบ่ง Dress6 เข้าส่วนบน/ล่างด้วยเส้นตัด

ใน runtime ต้องมีอย่างน้อย 40 garment pixels ทั้งก่อนและหลัง preprocessing ถ้าไม่พอให้ `unknown` พร้อมเหตุผลและรายการสีว่าง ไม่ใช้สีดำแทนข้อมูลที่ขาด Preprocessor เดิมใช้ ellipse erosion 5×5 เมื่อ mask มีอย่างน้อย 80 pixels ถ้าเหลือไม่ถึง 40 ให้ลอง 3×3 แล้วกลับไปใช้ mask เดิมหากยังไม่พอ พื้นที่ต่ำกว่า 80 ไม่ erosion กฎนี้ลดขอบปนเปื้อนบางกรณี แต่ไม่รับรองว่าตัดสิ่งปนเปื้อนหรือแสงเงาออกได้หมด

## M4 คำนวณอย่างไร

1. แปลง RGB uint8 ภายใน garment region เป็น CIELAB ใช้สเกล L* 0–100 และ a*/b* ที่จัด offset แล้ว ไม่ป้อน BGR ตรง ๆ
2. จัดกลุ่มด้วย `scipy.cluster.vq.kmeans2` จำนวน 4 clusters ใช้จุดเริ่มต้นจากลำดับ L* และ 12 iterations ไม่ใช้ descriptor 62 มิติหรือ MiniBatchKMeans ของ MLP
3. เปรียบเทียบ `[L*, a*, b*, chroma]` ของ cluster กับต้นแบบ 11 กลุ่มสีเดี่ยวของ UPPER หรือ LOWER โดยใช้ mean, inverse covariance และ prior ร่วมกับกฎ chroma/กรมท่าใน source
4. รวมคะแนน/เสียงของ clusters ตามสัดส่วนพิกเซล มีกฎรวมเสียงของเฉดที่ใกล้สีหลักเพื่อจัดการความต่างจากความสว่างบางช่วง กฎนี้ไม่ได้ลบพิกเซลออกจาก observed palette
5. พิจารณา Multicolor แยกจาก 11 สีเดี่ยว โดยนับสัดส่วน cluster รองที่ต่างจากสีหลักทั้งกลุ่มสีและระยะสี ไม่ใช่พบหลาย clusters แล้วสรุปเป็นหลายสีทันที

ต้นแบบ fit จาก training regions ส่วน thresholds เลือกด้วย calibration regions ของงานเดิม ไม่มีการ fit ใหม่เมื่อเปลี่ยนเว็บมาใช้ M4 จึงเรียกว่าเป็นวิธีต้นแบบที่เรียนรู้จากข้อมูลได้ แต่ไม่ใช่ neural network และไม่ใช่ zero-shot ที่ไม่เคยใช้ข้อมูลฝึก

Artifact ปัจจุบันมีเกณฑ์สัดส่วนสีรอง UPPER **0.42**, LOWER **0.31** โดย cluster รองต้องมีสีต่างจากสีหลักและมีระยะ chromatic อย่างน้อย 12 หรือระยะ CIELAB อย่างน้อย 22 ตาม source การนับ Multicolor นี้แยกจากกฎรวมเสียงของเฉดใกล้กัน ห้ามย่อเหลือเพียง “สีรองเกินเกณฑ์” จนละเงื่อนไขความต่างของสี

รายละเอียดการ fit/calibrate อยู่ใน [research_methods.py](../src/garment_color/research_methods.py) ของงานต้นทาง revision `1734ce3bf9665740ff4dca3a4c9395df4b65e9b5` ส่วน runtime ที่ export เป็น JSON และตัด dependency ของโมเดลอื่นออกอยู่ใน [color_methods.py ของเว็บ](https://github.com/folklazy/Body-Extraction-Human-WebApp/blob/7871d67537a15add9eb2634938dddc086867e8b1/inference/color_methods.py) ไม่มีการคัดลอก adapter อีกชุดมาไว้ใน repo นี้

## ชื่อสี ค่า RGB และคะแนนเป็นคนละค่า

| ข้อมูล | ความหมาย |
|---|---|
| M4 color IDs 1–12 | Dark, Medium, Light, Brown, Red, Pink, Yellow, Orange, Green, Blue, Purple, Multicolor ตามลำดับ |
| `soft_probs11` | คะแนน normalized ของ 11 สีเดี่ยว ก่อนกฎตัดสิน Multicolor ไม่ใช่ 12 logits ของ MLP หรือความน่าจะเป็นที่ปรับเทียบว่าคำตอบถูก |
| Observed RGB/HEX | median RGB ของพิกเซลในแต่ละ cluster ใช้เป็น swatch จากภาพจริง ไม่ใช่สีมาตรฐานประจำคลาส |
| Observed name | ชื่อเฉดตามกฎ LAB/HSV ของเว็บ มีคำศัพท์พื้นฐาน 18 กลุ่ม แยกจาก taxonomy 12 สีของตัวจำแนก |
| Pixel fraction | สัดส่วนพิกเซลของกลุ่มเฉดในบริเวณเสื้อผ้าที่ผ่าน preprocessing ไม่ใช่ detection confidence หรือ color accuracy |

คำศัพท์เฉด 18 กลุ่มคือ black, white, gray, red, maroon, orange, brown, beige, yellow, lime, green, olive, teal, sky_blue, blue, navy, purple และ pink ค่า HEX แตกต่างกันได้ภายในชื่อเดียว เมื่อหลาย clusters อยู่ในชื่อเดียวกัน เว็บรวมสัดส่วนและใช้ RGB ของ cluster ที่มีส่วนสนับสนุนมากที่สุดเป็นตัวแทน

ชื่อ Dark อาจรวมกรมท่าเข้ม และ Light อาจรวมครีมหรือโทนอ่อน จึงไม่เท่ากับชื่อ black/white เสมอไป Color ID12 หมายถึง Multicolor ใน taxonomy สี ส่วน native parsing ID12 หมายถึง Skirt เป็นคนละชุดรหัส

เว็บค้นหาจาก observed names และ HEX ที่บันทึก ไม่ใช้ M4 class IDs โดยตรง ตัวกรองส่วนบนและส่วนล่างเป็น AND ใน person observation เดียวกัน ผลเก่า MLP คง `algorithm_id` เดิม API ยังใช้ชื่อฟิลด์ `learned` เพื่อรองรับข้อมูลเดิม แต่ชื่อฟิลด์ไม่ได้หมายความว่า M4 เป็น MLP

ชื่อเฉดสำหรับค้นหาบันทึกจากกลุ่มที่มีสัดส่วนอย่างน้อย 10% สูงสุด 4 กลุ่ม ถ้าไม่มีให้ใช้กลุ่มที่มีสัดส่วนสูงสุด การค้นหาโทน HEX ใช้ระยะสีใน CIELAB ของ swatches ที่บันทึก มีค่า tolerance เริ่มต้น 28 และช่วงที่ API ยอมรับ 5–80 กฎค้นหานี้ไม่ได้เปลี่ยน color ID หรือเฉดที่บันทึกไว้ย้อนหลัง

## ผลเปรียบเทียบที่ใช้ประกอบการเลือก

| วิธี | ถูก / eligible regions | Strict Accuracy (%) | Macro-F1 fixed12 (%) |
|---|---:|---:|---:|
| MLP | 422/614 | **68.730** | 52.551 |
| M4 | 415/614 | 67.590 | **58.075** |

ใช้ค่าความละเอียดเต็มจาก [canonical metrics](../reports/color-methods-20261101/METHOD_RESULTS.csv) MLP สูงกว่า Accuracy 1.140 จุดเปอร์เซ็นต์ ส่วน M4 สูงกว่า Macro-F1 5.523 จุดเปอร์เซ็นต์ การเลือก M4 ใช้ในเว็บเป็นการเลือก configuration ใช้งานหลังเห็นผล ไม่เปลี่ยน primary metric หรือ [คำตัดสินเดิม](../registry/SELECTED_METHOD.json) ย้อนหลัง ไม่อ้างว่าดีกว่าทุกสีหรือมีนัยสำคัญทางสถิติ

Strict Accuracy นับจำนวน garment regions ที่ตอบ color ID ตรง reference หารด้วย 614 ส่วน Macro-F1 เฉลี่ย F1 ของทั้ง 12 สีเท่ากัน รายคลาสใช้ `2TP/(GT support + prediction support)` และให้ F1 เป็น 0 เมื่อ denominator เป็น 0 ตาม protocol เดิม ค่านี้เป็น region classification ไม่ใช่ pixel IoU หรือความแม่นยำของชื่อเฉด 18 กลุ่ม

ชุดประเมินเป็น 100 selected CCIHP validation images มี 97 ภาพที่ให้ eligible regions รวม 614 รายการ หน่วยประเมินคือคน × native garment category โดยใช้ GT garment masks บริเวณต้องมีอย่างน้อย 100 pixels และผ่านเกณฑ์ reference color ตาม [protocol](../EXPERIMENT_PROTOCOL.md) เว็บใช้ predicted masks และรวม garment categories เป็นส่วนบน/ล่าง จึงต่างทั้งคุณภาพ mask และหน่วยบริเวณ ห้ามนำ 67.590% ไปติดป้ายว่าเป็น Accuracy ของเว็บหรือ CCTV600

## Bindings และวิธีตรวจความพร้อม

| รายการ | ค่าที่ตรวจ |
|---|---|
| Website method key | `m4_lab` |
| Algorithm ID | `M4_CATEGORY_LAB_PROTOTYPES_v1` |
| Device | CPU; ใช้ NumPy/OpenCV/SciPy ใน model environment เดิม |
| Artifact relative to color checkout | `outputs/color-methods-20261101/m4_category_lab_prototypes_v1.json` |
| Artifact SHA256 | `a61547feb9aa5fef1ff9546a4078f2a97416498314def87381e2e8c2af893bad` |
| Research source revision | `1734ce3bf9665740ff4dca3a4c9395df4b65e9b5` |
| Website implementation reviewed | `7871d67537a15add9eb2634938dddc086867e8b1` |

JSON artifact แยกจาก Git และไม่ได้ดาวน์โหลดอัตโนมัติ การ clone repo ไม่ได้ทำให้ได้ fitted parameters หรือ dataset พร้อมใช้งาน ให้จัดเตรียม artifact ที่มีสิทธิ์ใช้และ hash ตรงกับ binding เว็บตรวจ selected adapter และ artifact; ไฟล์หายหรือ checksum ไม่ตรงต้องแสดงว่าไม่พร้อม ไม่ fallback เป็นวิธีอื่นเงียบ ๆ

คำสั่งอ่านสถานะจากโฟลเดอร์ **Body-Extraction-Human-WebApp**:

```bash
python3 scripts/color_method.py --status
```

คำสั่งนี้ตรวจค่าและบริการ ไม่เปิด inference/training การเปลี่ยนค่าหรือ restart เป็นอีกการกระทำหนึ่ง ให้อ่านคู่มือติดตั้งของเว็บและจัดการคิวก่อน ไม่ต้องติดตั้ง library เพิ่มหรือเปิด benchmark เพื่ออ่านสถานะ

## หลักฐานการใช้งานและสิ่งที่ยังไม่สรุป

หลักฐานเดิมของเว็บยืนยันพารามิเตอร์ตรงกับ M4 ต้นทาง และเทียบผล adapter 96 กรณีพร้อม saved observations ตามขอบเขตที่บันทึกไว้ รวมถึงไฟล์ภาพใหม่ที่ผ่าน API→Worker→YOLO→QANet→M4→DB/ไฟล์ บน server ที่มี Tesla T4 โดย M4 ใช้ CPU อ่าน [หลักฐานเดิม](https://github.com/folklazy/Body-Extraction-Human-WebApp/blob/7871d67537a15add9eb2634938dddc086867e8b1/docs/evidence/M4_SWITCH_20261130.json) การตรวจนี้ไม่ใช่ผล accuracy สีใหม่หรือการรับรองทุกภาพ

มี [CPU color-method timing](../REPORT.md#color-timing-v2) เพิ่มเมื่อ1ธันวาคม2026บน463บริเวณจาก200ภาพแรกCCTV600 โดยwarmup/จำนวนรอบเท่ากัน แต่ยังไม่มีการวัดความเร็วwebsite pipelineแบบควบคุมระหว่าง M4/MLP บน CCTV การใช้ CPU ไม่ได้พิสูจน์ว่า latency หรือหน่วยความจำรวมต่ำกว่าโดยอัตโนมัติ งานสีบน CPU ซ้อนกับงาน GPU ได้ จึงต้องแยก cumulative color work จากเวลารอผลสีท้าย pipeline ไม่รวมช่วงเวลาที่ซ้อนกันเป็น end-to-end latency ซ้ำ

ผลคือสีที่สังเกตภายใต้แสงและกล้องของภาพ ไม่ใช่สีวัสดุที่คงเดิมทุกสภาพแสง และไม่สามารถกู้สีจริงจากภาพ IR/grayscale ได้ ยังไม่มีสี GT ของ CCTV ที่ตรวจรับสำหรับประกาศความแม่นยำรวมของระบบ

## สิ่งที่คงไว้และขอบเขตการอัปเดต

ผลเจ็ดวิธี, predicted labels, confusion, frozen protocol/config, source code, fitted artifacts และ selection registry เดิมคงไว้ ไม่แก้ default engine ของไลบรารี ไม่รันรายงานด้วย generator เก่าทับหน้าเว็บหรือสรุปปัจจุบัน สคริปต์สร้างรายงานเปรียบเทียบเป็นเครื่องมือของผลเดิม; หากใช้ภายหลังต้องเก็บข้อความเชื่อม integration นี้ไว้แยกจากผล benchmark

ตรวจ metadata ปัจจุบันได้จาก `STUDY_STATE.json:website_integration` ส่วน `selected_method` ยังคงเป็นการเลือกทางวิจัยเดิม การปรับเอกสารครั้งนี้ไม่มี model calls, training, dependency install, service restart หรือผลทดลองใหม่ ไม่แก้ Word/PDF ของรายงานการฝึกงาน
