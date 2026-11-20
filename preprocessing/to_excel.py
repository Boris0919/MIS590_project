import pandas as pd

df1 = pd.read_parquet("data/games_clean.parquet")
df2 = pd.read_parquet("data/games_clean_sample.parquet")

# Excel 不能存 list，把 tags / genres / categories 轉成 "RPG, Indie" 這種文字
for col in ["tags", "genres", "categories"]:
    df1[col] = df1[col].apply(lambda x: ", ".join(x))
    df2[col] = df2[col].apply(lambda x: ", ".join(x))

# 1) 完整版（13 萬筆，檔案約 50–80 MB，存檔要 1–2 分鐘）
# df1.to_excel("data/games_clean.xlsx", index=False)

# 2) 小樣本版（500 筆，開得快，適合給組員看格式）
df2.to_excel("data/games_clean_sample.xlsx", index=False)

print("完成")