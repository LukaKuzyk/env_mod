"""
ЧАСТЬ 2. ILP-модель многокритериального выбора площадок

Используем файл sites_with_distance.csv, где уже есть:
site_id, lon, lat, area_ha, radius_m, pv_avg,
slope_score_avg, aspect_score_avg, lc_share_good,
suitability_avg, dist_infra_km
"""

import pandas as pd
from pulp import (
    LpProblem, LpMaximize, LpVariable,
    lpSum, LpBinary, PULP_CBC_CMD
)

# ---------- 1. Загрузка данных с расстояниями ----------

INPUT_OPT_CSV = "sites_with_distance.csv"
df = pd.read_csv(INPUT_OPT_CSV)

print("Всего площадок в файле:", len(df))
print(df.head())

required_cols = [
    "site_id", "area_ha", "pv_avg", "suitability_avg",
    "slope_score_avg", "lc_share_good", "dist_infra_km"
]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"В CSV для оптимизации не хватает колонок: {missing}")

# ---------- 2. Фильтрация по базовым ограничениям ----------

# минимальная площадь участка (га)
A_MIN = 20.0

# порог пригодности (например, отсекаем нижние 20 %)
S_MIN = df["suitability_avg"].quantile(0.2)

# уклон (берём только более-менее ровные участки)
SLOPE_MIN = 3.0

# доля хорошего land cover
LC_SHARE_MIN = 0.8

# максимально допустимое расстояние до дороги (км)
D_MAX = 10.0   # подстрой под свои значения, сейчас расстояния у тебя > 5 км

filtered = df[
    (df["area_ha"] >= A_MIN) &
    (df["suitability_avg"] >= S_MIN) &
    (df["slope_score_avg"] >= SLOPE_MIN) &
    (df["lc_share_good"] >= LC_SHARE_MIN) &
    (df["dist_infra_km"].notna()) &           # на всякий случай исключаем None
    (df["dist_infra_km"] <= D_MAX)
].copy()

print("После фильтров осталось площадок:", len(filtered))
if filtered.empty:
    raise ValueError("После фильтров не осталось ни одной площадки — ослабь пороги.")

# ---------- 3. Нормировка трёх критериев ----------

# пригодность
s_min, s_max = filtered["suitability_avg"].min(), filtered["suitability_avg"].max()
filtered["s_norm"] = (filtered["suitability_avg"] - s_min) / (s_max - s_min + 1e-9)

# PV
pv_min, pv_max = filtered["pv_avg"].min(), filtered["pv_avg"].max()
filtered["pv_norm"] = (filtered["pv_avg"] - pv_min) / (pv_max - pv_min + 1e-9)

# расстояние -> близость
d_min, d_max = filtered["dist_infra_km"].min(), filtered["dist_infra_km"].max()
filtered["dist_norm"] = (filtered["dist_infra_km"] - d_min) / (d_max - d_min + 1e-9)
filtered["closeness"] = 1.0 - filtered["dist_norm"]     # ближе к дороге => ближе к 1

print("Проверка нормировок:")
print(filtered[["s_norm", "pv_norm", "closeness"]].describe())

# ---------- 4. Взвешенная сумма критериев (utility) ----------

# Веса трёх целей (можно играться для разных сценариев)
w_s = 0.4   # вес пригодности
w_p = 0.4   # вес PV
w_d = 0.2   # вес близости к дороге

filtered["utility"] = (
    w_s * filtered["s_norm"] +
    w_p * filtered["pv_norm"] +
    w_d * filtered["closeness"]
)

print("Диапазон utility:", filtered["utility"].min(), "–", filtered["utility"].max())

# словари для solver'а
site_ids = filtered["site_id"].tolist()
area = dict(zip(site_ids, filtered["area_ha"]))
utility = dict(zip(site_ids, filtered["utility"]))

# ---------- 5. Параметры задачи размещения ----------

# максимальное количество ФВ-станций
P_MAX = 10          # например максимум 10 участков

# максимальная суммарная площадь (га)
A_MAX = 1000.0      # например максимум 1000 га

# ---------- 6. Постановка ILP-модели в PuLP ----------

model = LpProblem("Solar_Site_Selection_MultiObjective", LpMaximize)

# бинарные переменные x_i (1 — участок выбран, 0 — нет)
x = LpVariable.dicts("x", site_ids, lowBound=0, upBound=1, cat=LpBinary)

# целевая функция: максимизируем суммарную utility
model += lpSum(utility[i] * x[i] for i in site_ids), "Total_Utility"

# ограничение: максимум P_MAX выбранных площадок
model += lpSum(x[i] for i in site_ids) <= P_MAX, "Max_Number_of_Sites"

# ограничение: суммарная площадь не больше A_MAX
model += lpSum(area[i] * x[i] for i in site_ids) <= A_MAX, "Max_Total_Area"

# ---------- 7. Решение ----------

solver = PULP_CBC_CMD(msg=True)
model.solve(solver)

print("Статус решения:", model.status)  # 1 = Optimal

selected_ids = [i for i in site_ids if x[i].varValue == 1]
print("Выбрано площадок:", len(selected_ids))
print("Их site_id:", selected_ids)

# ---------- 8. Анализ результата ----------

sel_df = filtered[filtered["site_id"].isin(selected_ids)].copy()

print("\nВыбранные площадки (по убыванию utility):")
print(
    sel_df[
        ["site_id", "area_ha", "suitability_avg",
         "pv_avg", "dist_infra_km", "utility"]
    ].sort_values("utility", ascending=False)
)

print("\nСуммарная площадь (га):", sel_df["area_ha"].sum())
print("Средняя пригодность:", sel_df["suitability_avg"].mean())
print("Средний PV:", sel_df["pv_avg"].mean())
print("Среднее расстояние до дороги (км):", sel_df["dist_infra_km"].mean())

# Добавим колонку selected ко всем площадкам
df["selected"] = df["site_id"].isin(selected_ids).astype(int)

# Сохраним полный набор с флагом выбранности
df.to_csv("sites_with_selection_flag.csv", index=False)
print("Файл с флагом выбранности сохранён как sites_with_selection_flag.csv")
