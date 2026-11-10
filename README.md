# RAFIDAIN R7 — الرافدان

**محطة بحثية لذراعين روبوتيتين بسبع درجات حرية: من ورقة المواصفات إلى التصميم الميكانيكي، إلى بيئة تعلّم
تُشغِّل مئات النسخ بالتوازي، إلى كود C محقَّق جاهز للحرق على المتحكّم.**

الذراع اليمنى **«الفرات»** واليسرى **«دجلة»**.

![RAFIDAIN R7](docs/media/vis_overview.png)

> **English abstract.** RAFIDAIN R7 is a dual 7-DOF (S-R-S) arm research station built around Damiao quasi-direct-drive
> actuators. A single YAML specification drives a parametric CadQuery design (STEP, meshes, inertias from the solids, 24
> fit checks), MuJoCo 4.0 models whose drives reproduce the datasheet torque–speed envelopes, a batched learning
> environment (`mujoco.batch.Batch`, 1024 domain-randomised stations in parallel, ~19 k policy steps/s on a laptop CPU),
> and a three-layer controller: Newton–Euler feed-forward + MIT-mode joint impedance (500 Hz), a damped-least-squares
> task-space layer with null-space posture control, and a PPO residual policy with authority scheduling on top of a
> classical resolved-rate law (50 Hz). The controller is exported to dependency-free C99 and ONNX and verified
> number-for-number against the simulator before it is flashed.

---

## ما الذي يوجد هنا

| | |
|---|---|
| **ذراعان بسبع درجات حرية** | كتف كروي ومرفق ورسغ كروي، مدى 750 mm من الكتف، 6.36 kg للذراع، قابض بفكّين متزامنين وكاميرا عمق على الرسغ |
| **تصميم ميكانيكي حقيقي** | 16 محرّك Damiao بأبعادها وكتلها المنشورة، صفائح 7075، أغطية PA12-CF بفتحات تبريد، أنابيب كربون، حجيرتان للإلكترونيات، كل الكابلات داخل الهيكل. ملف STEP ملوّن + 24/24 فحص تركيب |
| **محاكاة دقيقة** | العطالات من حجوم المجسّمات، والمحرّكات بنموذج كهربائي يطابق نقاط ورقة البيانات، وتكميم حسّاسات بروتوكول CAN الحقيقي |
| **عشرات ومئات النسخ** | 1024 محطة تتدرّب في الوقت نفسه، لكل منها فيزياء مختلفة (كتل، احتكاك، كسب، تأخّر) — ≈ 380 ضعف الزمن الحقيقي |
| **أفضل طرق التحكّم مجتمعة** | نيوتن-أويلر + ممانعة المفاصل + أقل مربّعات مخمَّدة مع فضاء صفري + تعلّم معزَّز متبقٍّ بجدولة صلاحية |
| **جاهز للحرق** | كود C99 بلا مكتبات (282 KB مع الأوزان)، حلقة تحكّم زمنية بحمايات سلامة، ONNX لحاسوب لينكس، ومطابقة مع المحاكي حتى 10⁻¹³ |

## الصور

| المحطة | الرسغ والقابض |
|---|---|
| ![](docs/media/vis_front.png) | ![](docs/media/vis_wrist.png) |
| **«أشعة سينية»: المحرّكات (أحمر) واللوحات (أخضر) داخل الهيكل** | **مزرعة المحطات أثناء التعلّم** |
| ![](docs/media/xray_arm.png) | ![](docs/media/farm_36.png) |

الفيديوهات: [`docs/media/hero.mp4`](docs/media/hero.mp4) (محطة واحدة) و[`docs/media/farm_36.mp4`](docs/media/farm_36.mp4) (36 محطة بفيزياء مختلفة تشغّلها نفس الشبكة).

## التصميم باختصار

| المفصل | المحرّك | العزم المقنّن / الأقصى | المدى |
|---|---|---|---|
| J1 دوران الكتف | DM-J8009P-2EC | 20 / 40 N·m | ±155° |
| J2 رفع الكتف | DM-J8009P-2EC | 20 / 40 N·m | −20…117° |
| J3 دوران العضد | DM-J4340-2EC | 9 / 27 N·m | ±160° |
| J4 المرفق | DM-J4340-2EC | 9 / 27 N·m | −5…130° |
| J5 دوران الساعد | DM-J4310-2EC | 3 / 7 N·m | ±160° |
| J6 ميل الرسغ | DM-J4310-2EC | 3 / 7 N·m | ±125° |
| J7 دوران الشفة | DM-J4310-2EC | 3 / 7 N·m | ±160° |
| القابض | DM-J4310-2EC | 120 N لكل فكّ | 0–85 mm |

الحِمل: **0.65 kg مستمراً في أي وضعية، و1 kg في 95 % من وضعيات العمل فوق الطاولة**، و3.4 kg لمدّة قصيرة —
محسوبة من 40 000 وضعية بعطالات التصميم. التفاصيل الكاملة، والاشتقاقات، وميزانيات العزم والقدرة وناقل CAN في
**[`docs/DESIGN.md`](docs/DESIGN.md)**.

![](docs/figures/torque_budget.png)

## التحكّم: ثلاث طبقات

```
50 Hz   قانون السرعة الكلاسيكي + تصحيح متعلَّم (residual) بجدولة صلاحية تتلاشى قرب الهدف
50 Hz   طبقة فضاء المهمة: أقل مربّعات مخمَّدة + الفضاء الصفري (دوران المرفق) + حدود السرعة
500 Hz  المشغّلات بوضع MIT + تغذية أمامية بنيوتن-أويلر (جاذبية + كوريوليس)
```

الفيزياء والهندسة الكلاسيكية تتولّى ما تُتقنه (حمل الذراع، الدقّة النهائية، تجنّب المفردات)، والتعلّم يتولّى ما
تعجز عنه (الهروب من حدود المفاصل والنهايات المحلية، تجنّب اصطدام الذراعين ببعضهما وبالمحيط، استغلال الدرجة السابعة).

## النتائج

<!-- RESULTS -->

## من المحاكاة إلى المتحكّم

كل ما يحتاجه المتحكّم مولَّد من نفس النموذج، ثم يُقارَن رقماً برقم بالمحاكي قبل الحرق:

<!-- PARITY -->

دليل اللوحة المقترحة (STM32H723 بناقلَي CAN-FD أو Teensy 4.1)، والتوصيل، والمعايرة، وخطوات التشغيل الأول:
**[`firmware/README.md`](firmware/README.md)**.

## التشغيل

```bash
# مرة واحدة
py -3.11 -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install mujoco gymnasium cadquery pyyaml onnx onnxruntime
.venv\Scripts\python -m pip install -e .

# إعادة بناء كل شيء من المواصفات (CAD → النماذج → الميزانيات → الأشكال → جداول المتحكّم → الاختبارات)
.venv\Scripts\python scripts/build_all.py --policy runs/reach_v5/model_last.pt

# التدريب على 1024 محطة بالتوازي
.venv\Scripts\python scripts/train.py --envs 1024 --iters 1500 --name reach_v5

# التقييم المقارن، الأشكال، الفيديو
.venv\Scripts\python -m rafidain.learn.evaluate --policy runs/reach_v5/model_last.pt
.venv\Scripts\python scripts/make_figures.py --run runs/reach_v5 --eval docs/evaluation.json
.venv\Scripts\python -m rafidain.viz.videos farm --policy runs/reach_v5/model_last.pt --copies 36

# المتحكّم: توليد + مطابقة
.venv\Scripts\python -m rafidain.export.verify --policy runs/reach_v5/model_last.pt
```

المتطلّبات: Python 3.11، MuJoCo 4.0، PyTorch (يعمل على المعالج أو GPU)، CadQuery 2.8، و gcc (أصلي أو داخل WSL) لفحص المتحكّم.

## خريطة المشروع

[`MAP.md`](MAP.md) — وكل رقم منشور مصدره في [`docs/SOURCES.md`](docs/SOURCES.md).

## الكلفة التقريبية للمحرّكات (لمحطة كاملة)

| المحرّك | العدد | السعر التقريبي للقطعة (ت2 2026) | المجموع |
|---|---|---|---|
| DM-J8009P-2EC | 4 | ≈ 395 $ | ≈ 1 580 $ |
| DM-J4340-2EC | 4 | ≈ 155–215 $ | ≈ 620–860 $ |
| DM-J4310-2EC V1.1 | 8 (6 مفاصل + 2 قابض) | ≈ 116–120 $ | ≈ 930–960 $ |
| **المجموع** | 16 | | **≈ 3 100–3 400 $** |

أسعار تجزئة من المتاجر المذكورة في المصادر، بلا شحن ولا جمارك؛ يجب التحقّق قبل الطلب.

## حدود صريحة وما بعدها

- **لم يُبنَ العتاد بعد:** كل النتائج محاكاة. القيم الموسومة `[est]` تُقاس على العتاد بخطة [`scripts/sysid_plan.md`](scripts/sysid_plan.md) ثم يُعاد التدريب.
- **واجهات براغي المحرّكات تقديرية** ويجب مطابقتها برسومات الشركة قبل التشغيل الآلي.
- **المهمّة المدرَّبة:** الوصول الثنائي بموضع واتجاه كاملين. مهمّة رفع صندوق بالذراعين موجودة في النموذج ولم تُدرَّب بعد.
