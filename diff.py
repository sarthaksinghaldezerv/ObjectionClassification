import pandas as pd

# Load data
january_df = pd.read_csv("objection_analysis_january.csv")
july_df = pd.read_csv("objection_analysis_july.csv")

# Normalize categories (in case of stray spaces)
january_df["category_of_objection"] = january_df["category_of_objection"].str.strip()
july_df["category_of_objection"] = july_df["category_of_objection"].str.strip()

# 1. Objection count comparison by category
jan_counts = january_df["category_of_objection"].value_counts().rename("January")
july_counts = july_df["category_of_objection"].value_counts().rename("July")

objection_comparison = pd.concat([jan_counts, july_counts], axis=1).fillna(0).astype(int)
objection_comparison["Change"] = objection_comparison["July"] - objection_comparison["January"]

# 2. Resolution status comparison
jan_status = january_df["resolution_status"].value_counts().rename("January")
july_status = july_df["resolution_status"].value_counts().rename("July")

resolution_comparison = pd.concat([jan_status, july_status], axis=1).fillna(0).astype(int)
resolution_comparison["Change"] = resolution_comparison["July"] - resolution_comparison["January"]

# 3. New and disappeared objection categories
jan_categories = set(january_df["category_of_objection"])
july_categories = set(july_df["category_of_objection"])

new_categories = july_categories - jan_categories
disappeared_categories = jan_categories - july_categories

# 4. Print summaries
print("\n=== Objection Count Comparison ===")
print(objection_comparison)

print("\n=== Resolution Status Comparison ===")
print(resolution_comparison)

print("\n=== New Objection Categories in July ===")
print(list(new_categories))

print("\n=== Objection Categories Not Seen in July ===")
print(list(disappeared_categories))

# 5. Optional: save to Excel
with pd.ExcelWriter("objection_comparison_summary.xlsx") as writer:
    objection_comparison.to_excel(writer, sheet_name="Objection Counts")
    resolution_comparison.to_excel(writer, sheet_name="Resolution Status")
    pd.DataFrame(list(new_categories), columns=["New in July"]).to_excel(writer, sheet_name="New Categories", index=False)
    pd.DataFrame(list(disappeared_categories), columns=["Missing in July"]).to_excel(writer, sheet_name="Disappeared Categories", index=False)

print("\n✅ Summary exported to objection_comparison_summary.xlsx")
