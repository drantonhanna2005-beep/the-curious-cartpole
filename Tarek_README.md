# شغل طارق: Replay Buffer

## الملفات
- `replay_buffer.py`: كلاس `ReplayBuffer` (يتسلّم لميران ومحمد).
- `test_replay_buffer.py`: 20 اختبار (`python test_replay_buffer.py`، محتاج numpy بس).

## الواجهة المتفق عليها (للفريق)
```python
buf = ReplayBuffer(capacity=10000, seed=None)
buf.push(state, action, reward, next_state, done)
states, actions, rewards, next_states, dones = buf.sample(batch_size)
len(buf)                  # عدد التجارب المخزنة حاليًا
buf.is_ready(batch_size)  # اختياري: هل نقدر نسحب batch؟
```
| الناتج من `sample` | النوع | الشكل |
|---|---|---|
| states | float32 | (B, 4) |
| actions | int64 | (B,) |
| rewards | float32 | (B,) |
| next_states | float32 | (B, 4) |
| dones | float32 | (B,) |

الترتيب والأنواع نفس اللي `train_batch` في الـ PDF متوقعها، فمفيش تعديل مطلوب من ميران:
`torch.FloatTensor(states)` و `torch.LongTensor(actions).unsqueeze(1)` و `torch.FloatTensor(rewards).unsqueeze(1)` وهكذا.

## نقطة لازم الفريق يتفق عليها: terminated و truncated
الـ Buffer بيخزن قيمة واحدة اسمها `done`. **الاتفاق المقترح: `done = terminated` فقط.**

- `terminated`: العمود وقع فعلًا أو العربة خرجت من المسار، يعني حالة نهائية، ومفيش مكافأة مستقبلية.
- `truncated`: وصلنا لحد الـ 500 خطوة. الحالة مش نهائية، العمود لسه متوازن وله قيمة مستقبلية.

الـ PDF بيخزن `terminated or truncated`. ده معناه إن الـ Bellman target بيتصفّر عند الـ 500 خطوة، والـ agent بيتعلم إن النجاح الكامل ليه قيمة صفر. الصح:

```python
next_state, reward, terminated, truncated, _ = env.step(action)
buffer.push(state, action, reward, next_state, terminated)   # مش terminated or truncated
done = terminated or truncated                                # بس لإنهاء الـ while
```
محمد يعدّل ده في `train_dqn`، وميران ما يحتاجش يغيّر شيء (`(1 - dones)` شغالة زي ما هي).

## اللي اتأكد منه في الاختبارات
- التخزين: كل حقل بيتخزن صح وبيفضل متطابق مع باقي حقول نفس التجربة.
- Circular Buffer: لما يمتلئ، الجديد يستبدل الأقدم بالترتيب، والـ `len` ما يزيدش عن `capacity`.
- `sample`: أشكال وأنواع صحيحة، عشوائي وموزّع بالتساوي، من غير تكرار جوه الـ batch، وما بيرجّعش صفوف فاضية لو الـ buffer مش ممتلئ.
- الحماية من الأخطاء: capacity غير صالح، سحب عدد أكبر من المخزن، أو أبعاد state مختلفة، كلها بترمي `ValueError` برسالة واضحة.
- السرعة: 1000 سحبة بحجم 64 من buffer فيه 50000 تجربة خدت حوالي 0.01 ثانية.

## تحسينات عن كود الـ PDF
1. تخزين في مصفوفات numpy جاهزة بدل list من tuples: أسرع، وأقل استهلاك للذاكرة، وبيرجّع float32 مباشرة.
2. `np.random.choice(..., replace=False)` في الـ PDF بتعمل permutation للـ buffer كله عند كل سحبة، وده بطيء مع 50000 تجربة (في تجربة الـ buffer sizes). هنا بنستخدم `Generator.choice` الأسرع.
3. رسالة خطأ واضحة لو `batch_size` أكبر من المخزن (الـ PDF كان هيرمي خطأ غامض).
4. `seed` اختياري لتكرار النتائج في التجارب (مفيد لرغد وأنطون عند مقارنة الإعدادات).
5. التجربة بتتنسخ وقت `push`، فتعديل الـ state بعد كده ما يبوّظش الـ buffer.

## نقاط للمناقشة
- ليه Experience Replay؟ (كسر الارتباط بين الخطوات المتتالية وإعادة استخدام التجارب)
- ليه Circular Buffer؟ (ذاكرة ثابتة، والتجارب القديمة من سياسة أسوأ بتتشال)
- الربط بعلم الأعصاب: إعادة تشغيل التجارب في الـ hippocampus أثناء النوم لتثبيت الذاكرة (Memory Consolidation).
