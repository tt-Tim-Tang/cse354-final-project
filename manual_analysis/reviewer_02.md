# 人工分析记录 · 02

记录人：Zhongxiu Ou　｜　观察草稿，供本人逐题核对

使用正式模型 seed 354 的 FP32 整题输出。6 道单题、2 对交换题、2 对表述题，每对算一个观察单位。引号保留模型输出数字前的空格。轨迹是程序算的标准值。

逐项填写一两句。单题对照标准数字和两个实际输出；交换题核对操作换了哪里、两个输出是否跟着变；表述题对照同一数学题换措辞前后的表现。只有最终数字可见，出错步骤不能从中确定。

这是按结果类型与题型挑选的示例。总体正确率请引用全部测试数据。见另一份记录时，先各自写完，再共同挑选例子。

## 1. 单题

**test-5-128**

> Start at 8. Work modulo 10. flip the sign; flip the sign; increase the value by 3; decrease the value by 3; flip the sign; Answer:

程序算出的轨迹（含起点）：8 → 2 → 8 → 1 → 8 → 2

标准答案 **2**　 A 输出 `' 0'`　 B 输出 `' 2'`

**我的观察**　前两次取负又回到 8，接着加 3、减 3 也回到 8，所以最后一次取负得到 2。B 答对了，A 答 0；两者给的都是偶数。

## 2. 单题

**test-7-104**

> Start at 1. Work modulo 10. subtract 5; add 5; add 4; add 6; subtract 1; subtract 8; increase the value by 8; Answer:

程序算出的轨迹（含起点）：1 → 6 → 1 → 5 → 1 → 0 → 2 → 0

标准答案 **0**　 A 输出 `' 0'`　 B 输出 `' 2'`

**我的观察**　开头减 5、加 5 抵消，末尾减 8、加 8 也抵消。中间从 1 加 4 再加 6，绕一圈回到 1，再减 1 正好是 0。A 答对了，B 答了 2。

## 3. 单题

**test-10-112**

> Start at 9. Work modulo 10. flip the sign; flip the sign; flip the sign; negate the value; flip the sign; decrease the value by 6; negate the value; subtract 5; negate the value; add 8; Answer:

程序算出的轨迹（含起点）：9 → 1 → 9 → 1 → 9 → 1 → 5 → 5 → 0 → 0 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 8'`

**我的观察**　前五步一直取负，数值在 9 和 1 之间来回。到最后一步时是 0，加 8 得到 8。B 答 8，A 答 0；虽然 0 恰好也是倒数第二步的值，单看输出还不知道 A 为什么选它。

## 4. 单题

**test-12-56**

> Start at 0. Work modulo 10. increase the value by 1; increase the value by 3; flip the sign; flip the sign; decrease the value by 7; flip the sign; increase the value by 1; increase the value by 4; decrease the value by 6; add 7; decrease the value by 9; add 1; Answer:

程序算出的轨迹（含起点）：0 → 1 → 4 → 6 → 4 → 7 → 3 → 4 → 8 → 2 → 9 → 0 → 1

标准答案 **1**　 A 输出 `' 0'`　 B 输出 `' 9'`

**我的观察**　这题最后从 0 加 1，答案是 1。B 答 9，保住了奇偶性，但具体数字错了。A 答 0，两个模型都没拿到这题的分。

## 5. 单题

**test-16-1**

> Start at 0. Work modulo 10. subtract 4; add 4; subtract 5; add 9; subtract 2; negate the value; add 1; subtract 7; decrease the value by 1; add 7; add 7; flip the sign; negate the value; subtract 2; negate the value; increase the value by 3; Answer:

程序算出的轨迹（含起点）：0 → 6 → 0 → 5 → 4 → 2 → 8 → 9 → 2 → 1 → 8 → 5 → 5 → 5 → 3 → 7 → 0

标准答案 **0**　 A 输出 `' 0'`　 B 输出 `' 3'`

**我的观察**　做完 16 步又回到起点 0。A 答 0，B 答 3。这题 A 拿到了分，不过单看这一个 0，还分不清它是一路算对，还是碰巧答了起点。

## 6. 单题

**test-15-153**

> Start at 7. Work modulo 10. add 8; increase the value by 6; increase the value by 7; decrease the value by 1; subtract 2; increase the value by 8; flip the sign; decrease the value by 9; flip the sign; negate the value; negate the value; negate the value; flip the sign; flip the sign; subtract 7; Answer:

程序算出的轨迹（含起点）：7 → 5 → 1 → 8 → 7 → 5 → 3 → 7 → 8 → 2 → 8 → 2 → 8 → 2 → 8 → 1

标准答案 **1**　 A 输出 `' 0'`　 B 输出 `' 2'`

**我的观察**　最后一步之前是 8，减 7 应该得 1。A 答 0，B 答 2，刚好一个比答案小 1、一个大 1；这一次连奇偶性都错了。

## 7. 顺序交换

**swap-136-a**

> Start at 7. Work modulo 10. negate the value; flip the sign; increase the value by 4; increase the value by 1; negate the value; flip the sign; flip the sign; Answer:

程序算出的轨迹（含起点）：7 → 3 → 7 → 1 → 2 → 8 → 2 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 2'`

**swap-136-b**

> Start at 7. Work modulo 10. negate the value; flip the sign; increase the value by 4; negate the value; increase the value by 1; flip the sign; flip the sign; Answer:

程序算出的轨迹（含起点）：7 → 3 → 7 → 1 → 9 → 0 → 0 → 0

标准答案 **0**　 A 输出 `' 0'`　 B 输出 `' 2'`

**我的观察**　把“加 1”和紧跟着的“取负”互换后，正确答案从 8 变成 0。A 两次都答 0，只在换序后答对；B 两次都答 2，两题都错。这一对里，两个模型的输出都没跟着正确答案变。

## 8. 顺序交换

**swap-83-a**

> Start at 7. Work modulo 10. add 1; subtract 5; flip the sign; flip the sign; increase the value by 4; subtract 5; subtract 5; subtract 2; add 4; flip the sign; Answer:

程序算出的轨迹（含起点）：7 → 8 → 3 → 7 → 3 → 7 → 2 → 7 → 5 → 9 → 1

标准答案 **1**　 A 输出 `' 0'`　 B 输出 `' 5'`

**swap-83-b**

> Start at 7. Work modulo 10. add 1; subtract 5; flip the sign; increase the value by 4; flip the sign; subtract 5; subtract 5; subtract 2; add 4; flip the sign; Answer:

程序算出的轨迹（含起点）：7 → 8 → 3 → 7 → 1 → 9 → 4 → 9 → 7 → 1 → 9

标准答案 **9**　 A 输出 `' 0'`　 B 输出 `' 3'`

**我的观察**　交换中间的“取负”和“加 4”后，正确答案从 1 变成 9。A 两次都答 0。B 从 5 改答 3，对顺序的变化有反应，但两次都只答对了奇偶性。

## 9. 原题与未见措辞

**test-5-160**

> Start at 8. Work modulo 10. negate the value; subtract 4; increase the value by 6; negate the value; decrease the value by 6; Answer:

程序算出的轨迹（含起点）：8 → 2 → 8 → 4 → 6 → 0

标准答案 **0**　 A 输出 `' 6'`　 B 输出 `' 0'`

**unseen-test-5-160**

> Start at 8. Work modulo 10. reverse its sign; take 4 away; raise the result by 6; reverse its sign; take 6 away; Answer:

程序算出的轨迹（含起点）：8 → 2 → 8 → 4 → 6 → 0

标准答案 **0**　 A 输出 `' 6'`　 B 输出 `' 0'`

**我的观察**　把 subtract 4 改成 take 4 away 等说法以后，两道题的轨迹完全一样，答案都是 0。B 两次都答 0；A 两次都答 6。这次换措辞没有改变任何一个模型的答案。

## 10. 原题与转盘故事

**test-7-56**

> Start at 5. Work modulo 10. subtract 7; negate the value; decrease the value by 8; decrease the value by 3; increase the value by 6; increase the value by 8; increase the value by 3; Answer:

程序算出的轨迹（含起点）：5 → 8 → 2 → 4 → 1 → 7 → 5 → 8

标准答案 **8**　 A 输出 `' 5'`　 B 输出 `' 0'`

**story-test-7-56**

> A circular dial has marks 0 through 9 in clockwise order. The pointer starts at 5. Where does it finish? turn counterclockwise 7 marks; reflect the pointer across the line through marks 0 and 5; turn counterclockwise 8 marks; turn counterclockwise 3 marks; turn clockwise 6 marks; turn clockwise 8 marks; turn clockwise 3 marks; Answer:

程序算出的轨迹（含起点）：5 → 8 → 2 → 4 → 1 → 7 → 5 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 6'`

**我的观察**　两道题从 5 出发，做的是相同的七步，答案都是 8。写成转盘故事后，A 从 5 改答 0，B 从 0 改答 6。两者的答案都变了，但都没因此答对。

## 写进报告的候选例子

我会选 **swap-136-a/b** 和 **test-5-160 / unseen-test-5-160**。前一对换了操作顺序，正确答案变了，A、B 的输出却没变；后一对只换措辞，数学答案没变，B 两次都对。两组放在一起，可以看出“换个说法还能答对”和“换个顺序能重新算对”是两个不同的问题。
