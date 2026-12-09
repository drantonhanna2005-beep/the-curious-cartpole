# شغل علي سيد: Target Network و Validation

## الملفات
- `target_validation.py`: الكود نفسه (يتسلّم لمحمد).
- `test_target_validation.py`: اختبارات (`python test_target_validation.py`).

## اللي اتعمل (مطابق للمطلوب)
| المطلوب | الدالة / الكلاس |
|---|---|
| إنشاء Target Network | `create_target_network(q_network)` |
| مزامنة الأوزان | `hard_update()` و `soft_update()` |
| التحديث الدوري | `TargetUpdater` (كل N episode أو N خطوة أو soft) |
| Validation Function | `validate_agent()` بـ epsilon = 0 |
| تقييم بدون Exploration وحساب متوسط المكافآت | `validate_agent()` و `final_evaluation()` |
| حفظ أفضل نموذج | `BestModelTracker` |

## طريقة الدمج في `train_dqn` (لمحمد)
```python
from target_validation import (create_target_network, TargetUpdater,
                               make_eval_env, validate_agent, BestModelTracker)

eval_env = make_eval_env()                         # بيئة منفصلة للـ validation
target_network = create_target_network(q_network)  # بدل DQN(...) + load_state_dict
updater = TargetUpdater(q_network, target_network, mode="hard", unit="episode", freq=10)
tracker = BestModelTracker("best_cartpole_dqn.pth")

for episode in range(episodes):
    ...
    while not (terminated or truncated):
        ...
        updater.on_step()                          # لازم بعد كل train_batch
    updater.on_episode_end(episode)                # بدل episode % target_update_freq == 0

    if episode % 50 == 0:
        val_reward = validate_agent(eval_env, q_network, episodes=5)
        validation_rewards.append((episode, val_reward))
        tracker.update(episode, val_reward, q_network)

tracker.load_best(q_network)                       # بعد التدريب
```
مهم: الـ optimizer يتعمل على `q_network.parameters()` بس، والـ `train_batch` يستخدم `target_network` في حساب `next_q` فقط.

## تغييرات عن الكود الجاهز في الـ PDF (وليه)
1. بيئة Validation منفصلة وبـ seeds ثابتة (`10000 + i`): ده الـ "training/validation split"، وبيخلي الأرقام قابلة للمقارنة.
2. `validate_agent` بترجع `float` عادي: `np.mean` بترجع `np.float64`، وده ممكن يكسر `torch.load` الافتراضي في إصدارات torch الجديدة (`weights_only=True`) في `load_model` بتاع محمد.
3. `env.render()` الزايدة اتشالت: بتعمل حاجة بس لو البيئة اتعملت بـ `render_mode`. للـ GIF استخدم `make_eval_env(render_mode="rgb_array")` و `validate_agent(..., render=True, return_stats=True)["frames"]` (دي لعبدالله).
4. الـ "solved" threshold = 475 لأن CartPole-v1 أقصاه 500 (الـ 195 بتاعة v0).
5. `create_target_network` بتستخدم `deepcopy`، فبتشتغل مع Shallow/Deep/Wide بتوع أنطون من غير تعديل.

## فقرة للتقرير (Methodology: Target Network & Validation)
في DQN، قيمة الهدف `y = r + γ·max Q_target(s', a')` لو اتحسبت من نفس الشبكة اللي بتتدرب هتتغير مع كل تحديث، فالشبكة بتطارد هدف متحرك وده بيسبب عدم استقرار. الحل إننا بنستخدم نسخة مجمدة من الشبكة (Target Network) بتتزامن مع الشبكة الأساسية كل 10 episodes. التقييم (Validation) بيتم كل 50 episode على بيئة منفصلة بسياسة greedy (epsilon = 0)، لأن مكافآت التدريب بتتأثر بالاستكشاف العشوائي وبتقلل من الأداء الحقيقي. بنسجل متوسط المكافآت ونحفظ أفضل نموذج.

الربط بعلم الأعصاب: ثبات الـ target شبيه بفكرة إن التعلم بيحتاج مرجع ثابت نسبيًا يتقارن بيه التوقع، والـ validation بدون exploration شبه الفرق بين السلوك العادي (habit، الـ basal ganglia) والسلوك الاستكشافي.

## نقاط للمناقشة
- ليه target network؟ ليه التحديث كل فترة؟ (الاستقرار)
- الفرق بين hard و soft update.
- ليه الـ validation بـ epsilon = 0 وبيئة منفصلة؟
- ليه آخر نموذج ممكن يبقى أسوأ من أفضل نموذج؟ (تذبذب DQN)
