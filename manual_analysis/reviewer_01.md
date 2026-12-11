# 人工分析记录 · 01

记录人：Xianze Tang　｜　观察草稿，供本人逐题核对

使用正式模型 seed 354 的 FP32 整题输出。6 道单题、2 对交换题、2 对表述题，每对算一个观察单位。引号保留模型输出数字前的空格。轨迹是程序算的标准值。

逐项填写一两句。单题对照标准数字和两个实际输出；交换题核对操作换了哪里、两个输出是否跟着变；表述题对照同一数学题换措辞前后的表现。只有最终数字可见，出错步骤不能从中确定。

这是按结果类型与题型挑选的示例。总体正确率请引用全部测试数据。见另一份记录时，先各自写完，再共同挑选例子。

## 1. 单题

**test-8-146**

> Start at 1. Work modulo 10. negate the value; increase the value by 8; subtract 6; subtract 5; negate the value; add 8; subtract 3; subtract 4; Answer:

程序算出的轨迹（含起点）：1 → 9 → 7 → 1 → 6 → 4 → 2 → 9 → 5

标准答案 **5**　 A 输出 `' 0'`　 B 输出 `' 5'`

**我的观察**　这道 8 步题最后得到 5。B 答了 5，A 答了 0，连正确答案是奇数也没判断对。

## 2. 单题

**test-8-184**

> Start at 7. Work modulo 10. flip the sign; negate the value; decrease the value by 1; increase the value by 4; add 4; increase the value by 2; decrease the value by 7; increase the value by 1; Answer:

程序算出的轨迹（含起点）：7 → 3 → 7 → 6 → 0 → 4 → 6 → 9 → 0

标准答案 **0**　 A 输出 `' 0'`　 B 输出 `' 8'`

**我的观察**　同样是 8 步，这次是 A 答对了。最后一步是从 9 加 1，个位回到 0。B 答了 8，和 0 同为偶数，但数字错了。

## 3. 单题

**test-10-39**

> Start at 4. Work modulo 10. subtract 7; decrease the value by 2; subtract 7; negate the value; negate the value; decrease the value by 6; decrease the value by 4; add 6; flip the sign; add 1; Answer:

程序算出的轨迹（含起点）：4 → 7 → 5 → 8 → 2 → 8 → 2 → 8 → 4 → 6 → 7

标准答案 **7**　 A 输出 `' 0'`　 B 输出 `' 7'`

**我的观察**　最后两步是把 4 取负得到 6，再加 1 得到 7。B 的最终答案是 7，A 答了 0。这是 B 在超出训练长度的题上仍能答对的一个例子。

## 4. 单题

**test-9-191**

> Start at 1. Work modulo 10. subtract 4; add 8; add 6; decrease the value by 2; add 3; decrease the value by 6; add 1; decrease the value by 6; increase the value by 7; Answer:

程序算出的轨迹（含起点）：1 → 7 → 5 → 1 → 9 → 2 → 6 → 7 → 1 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 6'`

**我的观察**　这道题只有加减，没有取负，两个模型也都算错了。正确答案是 8，A 答 0，B 答 6。两个答案都是偶数，所以只看奇偶性会把两者都算对。

## 5. 单题

**test-13-191**

> Start at 5. Work modulo 10. negate the value; flip the sign; add 8; increase the value by 5; increase the value by 2; flip the sign; increase the value by 1; add 3; add 2; decrease the value by 7; negate the value; add 2; decrease the value by 8; Answer:

程序算出的轨迹（含起点）：5 → 5 → 5 → 3 → 8 → 0 → 0 → 1 → 4 → 6 → 9 → 1 → 3 → 5

标准答案 **5**　 A 输出 `' 5'`　 B 输出 `' 1'`

**我的观察**　做完 13 步刚好回到起点 5。A 答 5，B 答 1。单看这一题，区分不了 A 是算出了结果，还是碰巧报了起点。

## 6. 单题

**test-13-176**

> Start at 4. Work modulo 10. decrease the value by 8; decrease the value by 6; add 6; increase the value by 9; increase the value by 6; negate the value; flip the sign; increase the value by 3; negate the value; subtract 2; negate the value; increase the value by 9; add 6; Answer:

程序算出的轨迹（含起点）：4 → 6 → 0 → 6 → 5 → 1 → 9 → 1 → 4 → 6 → 4 → 6 → 5 → 1

标准答案 **1**　 A 输出 `' 6'`　 B 输出 `' 7'`

**我的观察**　正确答案是 1。A 答 6，B 答 7，两者都没答对；如果只问最后是奇数还是偶数，B 的答案是对的。

## 7. 顺序交换

**swap-5-a**

> Start at 3. Work modulo 10. add 6; decrease the value by 4; decrease the value by 6; increase the value by 6; subtract 4; decrease the value by 2; flip the sign; negate the value; subtract 6; subtract 6; subtract 7; Answer:

程序算出的轨迹（含起点）：3 → 9 → 5 → 9 → 5 → 1 → 9 → 1 → 9 → 3 → 7 → 0

标准答案 **0**　 A 输出 `' 0'`　 B 输出 `' 0'`

**swap-5-b**

> Start at 3. Work modulo 10. add 6; decrease the value by 4; decrease the value by 6; increase the value by 6; subtract 4; flip the sign; decrease the value by 2; negate the value; subtract 6; subtract 6; subtract 7; Answer:

程序算出的轨迹（含起点）：3 → 9 → 5 → 9 → 5 → 1 → 9 → 7 → 3 → 7 → 1 → 4

标准答案 **4**　 A 输出 `' 6'`　 B 输出 `' 0'`

**我的观察**　两题只交换了“减 2”和“取负”，正确答案就从 0 变成了 4。第一题 A、B 都答对；换序后 A 改答 6，B 还是答 0，两个模型都没得到 4。

## 8. 顺序交换

**swap-20-a**

> Start at 3. Work modulo 10. decrease the value by 7; negate the value; increase the value by 3; subtract 6; Answer:

程序算出的轨迹（含起点）：3 → 6 → 4 → 7 → 1

标准答案 **1**　 A 输出 `' 6'`　 B 输出 `' 3'`

**swap-20-b**

> Start at 3. Work modulo 10. decrease the value by 7; increase the value by 3; negate the value; subtract 6; Answer:

程序算出的轨迹（含起点）：3 → 6 → 9 → 1 → 5

标准答案 **5**　 A 输出 `' 6'`　 B 输出 `' 1'`

**我的观察**　把“取负”和“加 3”交换后，正确答案从 1 变成 5。A 两次都答 6。B 的输出确实随顺序从 3 变成了 1，但两次都只对了奇偶性。

## 9. 原题与未见措辞

**test-7-24**

> Start at 5. Work modulo 10. negate the value; subtract 5; subtract 1; decrease the value by 4; add 5; add 8; subtract 5; Answer:

程序算出的轨迹（含起点）：5 → 5 → 0 → 9 → 5 → 0 → 8 → 3

标准答案 **3**　 A 输出 `' 0'`　 B 输出 `' 5'`

**unseen-test-7-24**

> Start at 5. Work modulo 10. reverse its sign; take 5 away; take 1 away; take 4 away; raise the result by 5; raise the result by 8; take 5 away; Answer:

程序算出的轨迹（含起点）：5 → 5 → 0 → 9 → 5 → 0 → 8 → 3

标准答案 **3**　 A 输出 `' 0'`　 B 输出 `' 6'`

**我的观察**　把 subtract 5 换成 take 5 away 等同义说法后，每一步的标准值都一样，最后仍是 3。A 两次都答 0。B 在原题答 5，改写后答 6；换个说法以后，连原先答对的奇偶性也变了。

## 10. 原题与转盘故事

**test-8-167**

> Start at 9. Work modulo 10. negate the value; increase the value by 3; decrease the value by 7; increase the value by 1; negate the value; negate the value; negate the value; flip the sign; Answer:

程序算出的轨迹（含起点）：9 → 1 → 4 → 7 → 8 → 2 → 8 → 2 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 0'`

**story-test-8-167**

> A circular dial has marks 0 through 9 in clockwise order. The pointer starts at 9. Where does it finish? reflect the pointer across the line through marks 0 and 5; turn clockwise 3 marks; turn counterclockwise 7 marks; turn clockwise 1 marks; reflect the pointer across the line through marks 0 and 5; reflect the pointer across the line through marks 0 and 5; reflect the pointer across the line through marks 0 and 5; reflect the pointer across the line through marks 0 and 5; Answer:

程序算出的轨迹（含起点）：9 → 1 → 4 → 7 → 8 → 2 → 8 → 2 → 8

标准答案 **8**　 A 输出 `' 0'`　 B 输出 `' 5'`

**我的观察**　普通指令和转盘故事里，最后四次取负或镜像都会让数字在 8 和 2 之间来回，最后回到 8。A 两个版本都答 0；B 从 0 改答 5。两种写法下 B 都没答对，故事版的输出还从偶数变成了奇数。

## 写进报告的候选例子

我会选 **test-8-146** 和 **swap-20-a/b** 放在一起。前者展示 B 能把最终数字答对；后者里，B 对调换顺序确实给出了不同答案，而且两次都保住了奇偶性，却一次也没答对具体数字。这两个例子可以把“输出会随题目变化”和“算出了正确结果”讲清楚。
