from brain2.reply_intent import classify_reply

replies = [
    "眼皮有點重",
    "我覺得快撐不住了",
    "沒事，我精神很好",
    "還可以，繼續開沒問題",
    "我想吐"
]

for reply in replies:
    result = classify_reply(reply)
    print(f"「{reply}」→ {result}")
