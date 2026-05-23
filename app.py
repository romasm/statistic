"""Статистическое приложение.

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import io
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

import matplotlib.pyplot as plt
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
# Настройка страницы
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Статистический анализ",
    page_icon="📊",
    layout="wide",
)

ALPHA = 0.05


# ─────────────────────────────────────────────────────────────────────────────
# Утилиты
# ─────────────────────────────────────────────────────────────────────────────
def verdict(p: float, alpha: float = ALPHA) -> str:
    if np.isnan(p):
        return "p-значение не определено"
    if p < alpha:
        return (
            f"p = {p:.4f} < α = {alpha}. **Нулевая гипотеза отклоняется** — "
            "различия/связь статистически значимы."
        )
    return (
        f"p = {p:.4f} ≥ α = {alpha}. **Нулевая гипотеза не отклоняется** — "
        "статистически значимых различий/связи не обнаружено."
    )


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in numeric_columns(df)]


def all_columns(df: pd.DataFrame) -> list[str]:
    return df.columns.tolist()


def to_numeric_safe(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


# ─── Умная загрузка Excel ────────────────────────────────────────────────────
def _clean_label(s) -> str:
    if pd.isna(s):
        return ""
    txt = str(s).strip().replace("\n", " ").replace("\r", " ")
    while "  " in txt:
        txt = txt.replace("  ", " ")
    if txt.lower().startswith("unnamed"):
        return ""
    return txt


def _detect_header_rows(file, sheet: str) -> int:
    """Эвристика: сколько строк сверху — заголовки.
    Если в первой строке (header=0) большая доля «Unnamed:» → есть склейка с merged-ячейками,
    значит реальный заголовок занимает 2 строки.
    """
    probe = pd.read_excel(file, sheet_name=sheet, header=0, nrows=3)
    unnamed_ratio = sum(
        1 for c in probe.columns if str(c).startswith("Unnamed")
    ) / max(len(probe.columns), 1)
    # Также проверим: первая строка под заголовком содержит мало чисел?
    first_row_numeric_ratio = (
        probe.iloc[0].apply(lambda x: isinstance(x, (int, float)) and pd.notna(x)).mean()
        if len(probe) > 0
        else 1.0
    )
    if unnamed_ratio > 0.3 or first_row_numeric_ratio < 0.3:
        return 2
    return 1


def _flatten_multiindex_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Превращает MultiIndex-колонки в плоские осмысленные имена.
    Верхний уровень протягивается (ffill) через merged-ячейки.
    Имя = «<верх> · <низ>», но если низ пустой/Unnamed — оставляем только верх,
    и наоборот. Если оба пустые — col1, col2…
    """
    cols = df.columns
    if not isinstance(cols, pd.MultiIndex):
        # одноуровневый — почистим Unnamed
        new_cols = []
        seen: dict[str, int] = {}
        for i, c in enumerate(cols):
            name = _clean_label(c) or f"col{i + 1}"
            if name in seen:
                seen[name] += 1
                name = f"{name}__{seen[name]}"
            else:
                seen[name] = 0
            new_cols.append(name)
        df = df.copy()
        df.columns = new_cols
        return df

    # Многоуровневый: ffill верхний уровень
    top = [_clean_label(c[0]) for c in cols]
    last = ""
    for i, v in enumerate(top):
        if v == "":
            top[i] = last
        else:
            last = v
    bottoms = [_clean_label(c[1]) for c in cols]

    new_cols, seen = [], {}
    for i, (t, b) in enumerate(zip(top, bottoms)):
        if t and b and t.lower() != b.lower():
            name = f"{t} · {b}"
        elif b:
            name = b
        elif t:
            name = t
        else:
            name = f"col{i + 1}"
        # уникализация
        if name in seen:
            seen[name] += 1
            name = f"{name}__{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)

    df = df.copy()
    df.columns = new_cols
    return df


def load_excel_smart(file) -> pd.DataFrame:
    """Авто-режим: выбор листа + автоопределение многострочного заголовка."""
    xl = pd.ExcelFile(file)
    sheet = st.sidebar.selectbox("Лист", xl.sheet_names, key="xl_sheet")

    auto = st.sidebar.checkbox(
        "Авто-разбор заголовков и пустых столбцов",
        value=True,
        help="Сам определит, занимает ли заголовок 1 или 2 строки, "
             "протянет объединённые ячейки и склеит имена.",
    )

    if auto:
        n_header = _detect_header_rows(file, sheet)
        header_arg = list(range(n_header)) if n_header > 1 else 0
        raw = pd.read_excel(file, sheet_name=sheet, header=header_arg)
        raw = _flatten_multiindex_columns(raw)
        # Сбросим строки, где все значения NaN, и столбцы, целиком пустые
        raw = raw.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
        # Приведём object-колонки с числами к числам (где >80% значений парсятся)
        for c in raw.columns:
            if raw[c].dtype == object:
                num = pd.to_numeric(raw[c], errors="coerce")
                if num.notna().mean() >= 0.8 and num.notna().sum() >= 3:
                    raw[c] = num
        st.sidebar.caption(
            f"Загружен лист **«{sheet}»** · строк: {len(raw)} · столбцов: {raw.shape[1]} · "
            f"уровней заголовка: {n_header}"
        )
        return raw

    # Ручная настройка
    header_row = st.sidebar.number_input(
        "Строка заголовка (0-индекс)", 0, 10, 0, 1,
        help="Какая строка Excel содержит названия столбцов (с 0).",
    )
    skip_after = st.sidebar.number_input(
        "Пропустить строк после заголовка", 0, 10, 0, 1,
    )
    kwargs = {"sheet_name": sheet, "header": int(header_row)}
    if skip_after > 0:
        kwargs["skiprows"] = list(
            range(int(header_row) + 1, int(header_row) + 1 + int(skip_after))
        )
    df_manual = pd.read_excel(file, **kwargs)
    df_manual = df_manual.dropna(axis=1, how="all")
    return df_manual


# ─────────────────────────────────────────────────────────────────────────────
# Боковая панель: загрузка данных
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("📊 Статистический анализ")
st.sidebar.markdown("---")

st.sidebar.header("1. Данные")
source = st.sidebar.radio(
    "Источник данных",
    ["Загрузить файл", "Вставить из буфера", "Ручной ввод"],
    index=0,
)

# Загружаем «сырые» данные из выбранного источника; новый сигнатура → перезагрузка.
raw_df: pd.DataFrame | None = None
sig = None
load_error: str | None = None

if source == "Загрузить файл":
    file = st.sidebar.file_uploader("CSV или Excel", type=["csv", "xlsx", "xls"])
    if file is not None:
        try:
            if file.name.lower().endswith(".csv"):
                sep = st.sidebar.text_input("Разделитель", value=",", key="csv_sep")
                raw_df = pd.read_csv(file, sep=sep)
                sig = ("csv", file.name, file.size, sep)
            else:
                raw_df = load_excel_smart(file)
                sig = (
                    "xlsx",
                    file.name,
                    file.size,
                    st.session_state.get("xl_sheet"),
                )
        except Exception as e:  # noqa: BLE001
            load_error = str(e)

elif source == "Вставить из буфера":
    pasted = st.sidebar.text_area(
        "Вставьте таблицу (CSV или TSV)",
        height=200,
        placeholder="col1,col2\n1,2\n3,4",
        key="paste_text",
    )
    has_header_paste = st.sidebar.checkbox(
        "Первая строка — заголовки", value=True, key="paste_hdr"
    )
    sep_in = st.sidebar.text_input("Разделитель", value=",", key="paste_sep")
    if pasted.strip():
        try:
            actual_sep = "\t" if "\t" in pasted and sep_in == "," else sep_in
            raw_df = pd.read_csv(
                io.StringIO(pasted),
                sep=actual_sep,
                header=0 if has_header_paste else None,
            )
            sig = ("paste", hash(pasted), actual_sep, has_header_paste)
        except Exception as e:  # noqa: BLE001
            load_error = str(e)

elif source == "Ручной ввод":
    st.sidebar.markdown("**Пустая таблица**")
    n_init_cols = st.sidebar.number_input(
        "Сколько столбцов создать", 1, 30, 3, 1, key="manual_init_cols"
    )
    if st.sidebar.button("✨ Создать пустую таблицу", key="manual_init_btn") or (
        "working_df" not in st.session_state and "manual_init_done" not in st.session_state
    ):
        cols = {f"col{i + 1}": pd.Series([], dtype="object") for i in range(int(n_init_cols))}
        st.session_state.working_df = pd.DataFrame(cols)
        st.session_state.manual_init_done = True
        st.session_state.data_signature = ("manual", int(n_init_cols))
    sig = st.session_state.get("data_signature")

if load_error:
    st.sidebar.error(f"Ошибка чтения: {load_error}")

# Сигнатура изменилась → загружаем новые данные в рабочую таблицу
if raw_df is not None and st.session_state.get("data_signature") != sig:
    st.session_state.working_df = raw_df.copy().reset_index(drop=True)
    st.session_state.data_signature = sig
    # Сбросить состояние редактора, чтобы Streamlit перерисовал
    if "data_editor_state" in st.session_state:
        del st.session_state["data_editor_state"]

# Кнопка «сбросить правки» — заново загрузить сырые данные
if (
    raw_df is not None
    and "working_df" in st.session_state
    and st.sidebar.button("↩️ Сбросить правки (перечитать источник)")
):
    st.session_state.working_df = raw_df.copy().reset_index(drop=True)
    if "data_editor_state" in st.session_state:
        del st.session_state["data_editor_state"]
    st.rerun()

if "working_df" not in st.session_state:
    st.title("📊 Статистический анализ")
    st.info(
        "Загрузите данные через боковую панель, чтобы начать.\n\n"
        "После загрузки таблица откроется в **редакторе** — можно будет править "
        "ячейки, добавлять/удалять строки и столбцы, а затем переключаться "
        "к разделам анализа."
    )
    st.stop()

df = st.session_state.working_df
def section_editor(df: pd.DataFrame) -> pd.DataFrame:
    st.title("✏️ Просмотр и редактирование данных")
    st.caption(
        "Кликайте по ячейкам, чтобы править значения. **+** под таблицей — "
        "добавить строку. Чтобы добавить столбец — нажмите **+** в правой части "
        "заголовка. **Ctrl+V** в ячейку вставляет блок из Excel/Google Sheets. "
        "Все правки сразу подхватываются разделами анализа."
    )

    # Кнопки управления столбцами
    cc1, cc2, cc3, cc4 = st.columns([2, 2, 2, 3])
    with cc1:
        new_col_name = st.text_input(
            "Имя нового столбца", "", key="new_col_name",
            placeholder="например: Группа",
        )
    with cc2:
        new_col_type = st.selectbox(
            "Тип", ["Текст", "Число"], key="new_col_type"
        )
    with cc3:
        st.write("")  # выравнивание
        st.write("")
        if st.button("➕ Добавить столбец", key="add_col_btn") and new_col_name:
            if new_col_name not in df.columns:
                df[new_col_name] = pd.Series(
                    [np.nan] * len(df),
                    dtype="float64" if new_col_type == "Число" else "object",
                )
                st.session_state.working_df = df
                st.rerun()
    with cc4:
        cols_to_drop = st.multiselect(
            "Удалить столбцы", df.columns.tolist(), key="drop_cols"
        )
        if st.button("🗑️ Удалить выбранные", key="drop_btn") and cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            st.session_state.working_df = df
            st.rerun()

    # ── Быстрая вставка строк из буфера ───────────────────────────────────
    with st.expander("📋 Быстрая вставка из буфера (Excel / текст)", expanded=False):
        st.markdown(
            "Скопируйте ячейки из Excel/Google Sheets или вставьте текст. "
            "Каждый **перевод строки** → новая строка таблицы; столбцы — "
            "по табуляции, запятой, точке с запятой или пробелу (определяется "
            "автоматически). Число строк/столбцов адаптируется автоматически."
        )
        c1, c2 = st.columns([3, 1])
        with c1:
            paste_text = st.text_area(
                "Вставьте сюда (Ctrl+V)",
                height=160,
                key="paste_text_main",
                placeholder="1\t2\t3\n4\t5\n6\t7\t8\t9",
            )
        with c2:
            paste_mode = st.radio(
                "Режим",
                ["Добавить к таблице", "Заменить таблицу"],
                key="paste_mode_main",
            )
            sep_choice = st.selectbox(
                "Разделитель столбцов",
                ["Авто", "Табуляция (Tab)", "Запятая (,)",
                 "Точка с запятой (;)", "Пробел"],
                key="paste_sep_main",
            )
            has_header = st.checkbox(
                "Первая строка — заголовки", value=False, key="paste_hdr_main"
            )
            do_paste = st.button("⬇️ Применить", key="paste_apply_main")

        if do_paste and paste_text.strip():
            text = paste_text.replace("\r\n", "\n").replace("\r", "\n")
            raw_lines = [ln for ln in text.split("\n") if ln.strip() != ""]
            sep_map = {
                "Табуляция (Tab)": "\t",
                "Запятая (,)": ",",
                "Точка с запятой (;)": ";",
                "Пробел": None,
            }
            if sep_choice == "Авто":
                sample = raw_lines[0] if raw_lines else ""
                if "\t" in sample:
                    sep_used = "\t"
                elif ";" in sample:
                    sep_used = ";"
                elif "," in sample:
                    sep_used = ","
                else:
                    sep_used = None
            else:
                sep_used = sep_map[sep_choice]

            def split_line(line: str) -> list[str]:
                if sep_used is None:
                    return line.split()
                return [cell.strip() for cell in line.split(sep_used)]

            rows = [split_line(ln) for ln in raw_lines]
            max_cols = max(len(r) for r in rows)
            rows = [r + [""] * (max_cols - len(r)) for r in rows]

            if has_header and len(rows) >= 2:
                headers = [h if h else f"col{i + 1}" for i, h in enumerate(rows[0])]
                data_rows = rows[1:]
            else:
                headers = [f"col{i + 1}" for i in range(max_cols)]
                data_rows = rows

            def coerce_num(v):
                if isinstance(v, str):
                    v = v.strip().replace(" ", "").replace(",", ".")
                    if v == "":
                        return np.nan
                    try:
                        return float(v)
                    except ValueError:
                        return v
                return v

            new_df = pd.DataFrame(data_rows, columns=headers)
            for col in new_df.columns:
                converted = new_df[col].map(coerce_num)
                # Если большинство значений — числа, приводим тип
                if pd.to_numeric(converted, errors="coerce").notna().mean() >= 0.8:
                    new_df[col] = pd.to_numeric(converted, errors="coerce")
                else:
                    new_df[col] = converted

            if paste_mode == "Заменить таблицу":
                st.session_state.working_df = new_df.reset_index(drop=True)
            else:
                base = st.session_state.working_df.copy()
                # Объединяем по выравниванию имён столбцов
                for col in new_df.columns:
                    if col not in base.columns:
                        base[col] = np.nan
                for col in base.columns:
                    if col not in new_df.columns:
                        new_df[col] = np.nan
                new_df = new_df[base.columns]
                st.session_state.working_df = pd.concat(
                    [base, new_df], ignore_index=True
                )

            st.session_state.paste_text_main = ""
            if "data_editor_state" in st.session_state:
                del st.session_state["data_editor_state"]
            st.success(f"Добавлено строк: **{len(new_df)}**.")
            st.rerun()

    # ── Сам редактор ──────────────────────────────────────────────────────
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        key="data_editor_state",
        hide_index=False,
        height=500,
    )
    st.session_state.working_df = edited

    n_rows = len(edited.dropna(how="all"))
    n_cols = edited.shape[1]
    st.caption(f"Строк: **{n_rows}**  ·  столбцов: **{n_cols}**")

    return edited


if df.empty and source != "Ручной ввод":
    st.title("📊 Статистический анализ")
    st.info("Данные пусты. Проверьте источник.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.header("2. Раздел анализа")
section = st.sidebar.radio(
    "Выберите раздел",
    [
        "Редактор данных",
        "Описательная статистика",
        "Частотный анализ",
        "Сравнительный анализ",
        "Корреляционный анализ",
    ],
)

st.sidebar.markdown("---")
alpha_ui = st.sidebar.number_input(
    "Уровень значимости α",
    min_value=0.001,
    max_value=0.5,
    value=ALPHA,
    step=0.01,
    format="%.3f",
)


# Раздел «Редактор данных» определён выше как section_editor()


# ─────────────────────────────────────────────────────────────────────────────
# Раздел: Описательная статистика
# ─────────────────────────────────────────────────────────────────────────────
def descriptive_metric(s: pd.Series) -> pd.DataFrame:
    s = to_numeric_safe(s)
    if s.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "Показатель": [
                "Объём (n)",
                "Среднее",
                "Медиана",
                "Мода",
                "Стд. отклонение",
                "Дисперсия",
                "Минимум",
                "Q1 (25%)",
                "Q3 (75%)",
                "IQR",
                "Максимум",
                "Асимметрия",
                "Эксцесс",
                "Коэф. вариации, %",
                "Станд. ошибка среднего",
                "95% ДИ среднего (низ)",
                "95% ДИ среднего (верх)",
            ],
            "Значение": [
                int(s.count()),
                round(s.mean(), 4),
                round(s.median(), 4),
                round(s.mode().iloc[0], 4) if not s.mode().empty else np.nan,
                round(s.std(ddof=1), 4),
                round(s.var(ddof=1), 4),
                round(s.min(), 4),
                round(s.quantile(0.25), 4),
                round(s.quantile(0.75), 4),
                round(s.quantile(0.75) - s.quantile(0.25), 4),
                round(s.max(), 4),
                round(stats.skew(s), 4),
                round(stats.kurtosis(s), 4),
                round(s.std(ddof=1) / s.mean() * 100, 2) if s.mean() else np.nan,
                round(s.sem(), 4),
                round(s.mean() - 1.96 * s.sem(), 4),
                round(s.mean() + 1.96 * s.sem(), 4),
            ],
        }
    )


def descriptive_ordinal(s: pd.Series) -> pd.DataFrame:
    s = to_numeric_safe(s)
    if s.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "Показатель": [
                "Объём (n)",
                "Медиана",
                "Мода",
                "Минимум",
                "Q1 (25%)",
                "Q3 (75%)",
                "IQR",
                "Максимум",
            ],
            "Значение": [
                int(s.count()),
                round(s.median(), 4),
                round(s.mode().iloc[0], 4) if not s.mode().empty else np.nan,
                round(s.min(), 4),
                round(s.quantile(0.25), 4),
                round(s.quantile(0.75), 4),
                round(s.quantile(0.75) - s.quantile(0.25), 4),
                round(s.max(), 4),
            ],
        }
    )


def descriptive_nominal(s: pd.Series) -> pd.DataFrame:
    s = s.dropna()
    if s.empty:
        return pd.DataFrame()
    counts = s.value_counts()
    freq = counts / counts.sum() * 100
    return pd.DataFrame(
        {
            "Категория": counts.index.astype(str),
            "Частота": counts.values,
            "Доля, %": freq.round(2).values,
        }
    )


def normality_block(s: pd.Series) -> None:
    s = to_numeric_safe(s)
    if len(s) < 3:
        st.info("Для проверки нормальности нужно ≥ 3 значений.")
        return
    if len(s) <= 5000:
        w, p = stats.shapiro(s)
        st.markdown(
            f"**Тест Шапиро–Уилка:** W = {w:.4f}, p = {p:.4f}  →  "
            + ("распределение **отличается** от нормального"
               if p < alpha_ui else "распределение **согласуется** с нормальным")
        )
    ks_stat, ks_p = stats.kstest(
        (s - s.mean()) / s.std(ddof=1), "norm"
    )
    st.markdown(
        f"**Тест Колмогорова–Смирнова:** D = {ks_stat:.4f}, p = {ks_p:.4f}"
    )


def section_descriptive(df: pd.DataFrame) -> None:
    st.title("Описательная статистика")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        col = st.selectbox("Переменная", all_columns(df))
        scale = st.radio(
            "Тип шкалы",
            ["Метрическая", "Порядковая", "Номинативная"],
            index=0 if col in numeric_columns(df) else 2,
        )
        group_by = st.selectbox(
            "Сгруппировать по (опц.)",
            ["— нет —"] + categorical_columns(df),
        )

    with col_right:
        st.subheader(f"Переменная: «{col}»  ·  шкала: {scale.lower()}")

        def compute(series: pd.Series) -> pd.DataFrame:
            if scale == "Метрическая":
                return descriptive_metric(series)
            if scale == "Порядковая":
                return descriptive_ordinal(series)
            return descriptive_nominal(series)

        if group_by == "— нет —":
            st.dataframe(compute(df[col]), use_container_width=True, hide_index=True)
        else:
            for g, sub in df.groupby(group_by):
                st.markdown(f"**{group_by} = {g}**  (n = {len(sub)})")
                st.dataframe(compute(sub[col]), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Визуализация")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        try:
            if scale in ("Метрическая", "Порядковая"):
                s = to_numeric_safe(df[col])
                if group_by == "— нет —":
                    ax.hist(s, bins=20, edgecolor="black", alpha=0.75)
                    ax.set_ylabel("Частота")
                    ax.set_xlabel(col)
                else:
                    sns.boxplot(data=df, x=group_by, y=col, ax=ax)
            else:
                vc = df[col].value_counts()
                ax.bar(vc.index.astype(str), vc.values, edgecolor="black")
                ax.set_ylabel("Частота")
                ax.tick_params(axis="x", rotation=45)
            st.pyplot(fig, clear_figure=True)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Не удалось построить график: {e}")

        if scale == "Метрическая":
            st.markdown("---")
            st.subheader("Проверка нормальности")
            normality_block(df[col])


# ─────────────────────────────────────────────────────────────────────────────
# Раздел: Частотный анализ
# ─────────────────────────────────────────────────────────────────────────────
def frequency_one(df: pd.DataFrame) -> None:
    st.markdown("### Одномерное частотное распределение")
    col = st.selectbox("Переменная", all_columns(df), key="freq_col")
    s = df[col].dropna()
    if s.empty:
        st.info("Нет данных.")
        return

    # Если переменная числовая с большим числом уникальных — предложить биннинг
    n_unique = s.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(s)
    if is_numeric and n_unique > 15:
        use_bins = st.checkbox(
            "Сгруппировать в интервалы (биннинг)", value=True, key="freq_bin"
        )
        if use_bins:
            nbins = st.slider("Количество интервалов", 3, 30, 10, key="freq_nbins")
            s = pd.cut(s, bins=nbins, include_lowest=True).astype(str)

    counts = s.value_counts(dropna=False).sort_index() if not is_numeric or s.dtype == object else s.value_counts().sort_index()
    total = counts.sum()
    rel = counts / total * 100
    cum = counts.cumsum()
    cum_rel = rel.cumsum()
    table = pd.DataFrame(
        {
            "Категория": counts.index.astype(str),
            "Частота (f)": counts.values,
            "Доля, % (p)": rel.round(2).values,
            "Накопл. частота (F)": cum.values,
            "Накопл. доля, %": cum_rel.round(2).values,
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption(f"Всего наблюдений: {int(total)} · Уникальных категорий: {len(counts)}")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(table["Категория"], table["Частота (f)"], edgecolor="black", alpha=0.8)
    ax.set_ylabel("Частота")
    ax.set_xlabel(col)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig, clear_figure=True)


def frequency_cross(df: pd.DataFrame) -> None:
    st.markdown("### Двумерное частотное распределение (таблица сопряжённости)")
    cols = all_columns(df)
    row = st.selectbox("Строки", cols, key="cross_row")
    col = st.selectbox("Столбцы", cols, index=min(1, len(cols) - 1), key="cross_col")
    if row == col:
        st.warning("Выберите разные переменные.")
        return
    normalize = st.radio(
        "Проценты по",
        ["— только частоты —", "по строкам", "по столбцам", "по всей таблице"],
        horizontal=True,
        key="cross_norm",
    )
    ct = pd.crosstab(df[row], df[col], margins=True, margins_name="Σ")
    st.markdown("**Частоты:**")
    st.dataframe(ct, use_container_width=True)

    if normalize != "— только частоты —":
        norm_map = {
            "по строкам": "index",
            "по столбцам": "columns",
            "по всей таблице": "all",
        }
        pct = pd.crosstab(
            df[row], df[col], normalize=norm_map[normalize]
        ) * 100
        st.markdown(f"**Проценты ({normalize}):**")
        st.dataframe(pct.round(2), use_container_width=True)

    # χ² для справки
    raw_ct = pd.crosstab(df[row], df[col])
    if raw_ct.size > 1:
        chi2, p, dof, _ = stats.chi2_contingency(raw_ct)
        n = raw_ct.values.sum()
        k = min(raw_ct.shape) - 1
        v = np.sqrt(chi2 / (n * k)) if k > 0 else np.nan
        st.caption(
            f"Связь категорий (χ²): χ² = {chi2:.3f}, df = {dof}, p = {p:.4f}, "
            f"V Крамера = {v:.3f}"
        )


def section_frequency(df: pd.DataFrame) -> None:
    st.title("Частотный анализ")
    tab1, tab2 = st.tabs(["Одна переменная", "Таблица сопряжённости (две переменные)"])
    with tab1:
        frequency_one(df)
    with tab2:
        frequency_cross(df)


# ─────────────────────────────────────────────────────────────────────────────
# Раздел: Сравнительный анализ (непараметрические критерии)
# ─────────────────────────────────────────────────────────────────────────────
def mann_whitney_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### U-критерий Манна–Уитни  \n"
        "*Независимые выборки, 2 группы, порядковые или метрические данные.*"
    )
    val_col = st.selectbox("Зависимая переменная", numeric_columns(df), key="mw_val")
    grp_col = st.selectbox("Группирующая переменная", all_columns(df), key="mw_grp")
    groups = df[grp_col].dropna().unique().tolist()
    if len(groups) < 2:
        st.warning("В группирующей переменной меньше 2 уровней.")
        return
    chosen = st.multiselect("Выберите 2 уровня", groups, default=groups[:2], key="mw_lev")
    if len(chosen) != 2:
        st.info("Выберите ровно 2 уровня.")
        return
    a = to_numeric_safe(df.loc[df[grp_col] == chosen[0], val_col])
    b = to_numeric_safe(df.loc[df[grp_col] == chosen[1], val_col])
    if len(a) < 2 or len(b) < 2:
        st.warning("Слишком мало наблюдений.")
        return
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    z = (u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    r = abs(z) / np.sqrt(n1 + n2)
    st.write(
        pd.DataFrame(
            {
                "Группа": [str(chosen[0]), str(chosen[1])],
                "n": [n1, n2],
                "Медиана": [a.median(), b.median()],
                "Среднее ранг.": [
                    stats.rankdata(np.concatenate([a, b]))[:n1].mean(),
                    stats.rankdata(np.concatenate([a, b]))[n1:].mean(),
                ],
            }
        )
    )
    st.markdown(
        f"**U = {u:.3f}**, Z ≈ {z:.3f}, **p = {p:.4f}**, r = {r:.3f}"
    )
    st.success(verdict(p, alpha_ui))


def kruskal_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### H-критерий Краскела–Уоллиса  \n"
        "*Независимые выборки, 3 и более групп, порядковые или метрические данные.*"
    )
    val_col = st.selectbox("Зависимая переменная", numeric_columns(df), key="kw_val")
    grp_col = st.selectbox("Группирующая переменная", all_columns(df), key="kw_grp")
    groups = df[grp_col].dropna().unique().tolist()
    if len(groups) < 3:
        st.warning("Нужно ≥ 3 уровней. Используйте Манна–Уитни.")
        return
    arrays = [to_numeric_safe(df.loc[df[grp_col] == g, val_col]) for g in groups]
    if any(len(a) < 2 for a in arrays):
        st.warning("В каждой группе должно быть ≥ 2 наблюдений.")
        return
    h, p = stats.kruskal(*arrays)
    summary = pd.DataFrame(
        {
            "Группа": [str(g) for g in groups],
            "n": [len(a) for a in arrays],
            "Медиана": [a.median() for a in arrays],
        }
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.markdown(f"**H = {h:.3f}**, df = {len(groups) - 1}, **p = {p:.4f}**")
    st.success(verdict(p, alpha_ui))

    if p < alpha_ui:
        st.markdown("**Парные сравнения (Манн–Уитни, поправка Бонферрони):**")
        rows = []
        m = len(groups) * (len(groups) - 1) // 2
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                u, pp = stats.mannwhitneyu(arrays[i], arrays[j], alternative="two-sided")
                rows.append(
                    {
                        "Пара": f"{groups[i]} — {groups[j]}",
                        "U": round(u, 3),
                        "p": round(pp, 4),
                        "p · m (Бонф.)": round(min(pp * m, 1.0), 4),
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _log_p_table(table: np.ndarray, row_sums: np.ndarray, col_sums: np.ndarray, N: int) -> float:
    """log-вероятность таблицы при условных маргинальных суммах (multivariate hypergeometric)."""
    from math import lgamma
    return (
        sum(lgamma(r + 1) for r in row_sums)
        + sum(lgamma(c + 1) for c in col_sums)
        - lgamma(N + 1)
        - sum(lgamma(int(x) + 1) for x in table.flatten())
    )


def fisher_freeman_halton(ct: pd.DataFrame, n_sim: int = 10000, seed: int = 42) -> tuple[float, int]:
    """Monte Carlo p-value для критерия Фишера–Фримана–Холтона (r×c таблицы)."""
    obs = np.asarray(ct.values, dtype=int)
    row = obs.sum(axis=1)
    col = obs.sum(axis=0)
    N = int(obs.sum())
    log_p_obs = _log_p_table(obs, row, col, N)

    rng = np.random.default_rng(seed)
    rt = stats.random_table(row, col, seed=rng)
    sims = rt.rvs(size=n_sim)  # shape (n_sim, r, c)
    log_p_sim = np.array([_log_p_table(s, row, col, N) for s in sims])
    # P = доля таблиц, не более вероятных, чем наблюдённая (с поправкой +1)
    count = int(np.sum(log_p_sim <= log_p_obs + 1e-12))
    p = (count + 1) / (n_sim + 1)
    return p, count


def chi2_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### Критерий χ² Пирсона  \n"
        "*Независимые выборки, номинативные данные. Таблица сопряжённости r×c.*"
    )
    row_col = st.selectbox("Строки (фактор 1)", all_columns(df), key="chi_row")
    col_col = st.selectbox("Столбцы (фактор 2)", all_columns(df), key="chi_col")
    if row_col == col_col:
        st.warning("Выберите разные переменные.")
        return
    ct = pd.crosstab(df[row_col], df[col_col])
    st.markdown("**Таблица сопряжённости (наблюдаемые частоты):**")
    st.dataframe(ct, use_container_width=True)

    chi2, p, dof, expected = stats.chi2_contingency(ct)
    st.markdown("**Ожидаемые частоты:**")
    st.dataframe(
        pd.DataFrame(expected, index=ct.index, columns=ct.columns).round(2),
        use_container_width=True,
    )
    n = ct.values.sum()
    k = min(ct.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * k)) if k > 0 else np.nan

    # Поправка Йейтса для 2×2
    yates_line = ""
    if ct.shape == (2, 2):
        chi2_y, p_y, _, _ = stats.chi2_contingency(ct, correction=True)
        yates_line = f"  \nС поправкой Йейтса: χ² = {chi2_y:.3f}, p = {p_y:.4f}"

    # G-тест (отношение правдоподобия) — полезен при малых ожидаемых
    g_chi2, g_p, _, _ = stats.chi2_contingency(ct, lambda_="log-likelihood")

    st.markdown(
        f"**χ² Пирсона = {chi2:.3f}**, df = {dof}, **p = {p:.4f}**, "
        f"V Крамера = {cramers_v:.3f}"
        f"{yates_line}  \n"
        f"G-критерий (log-likelihood): G = {g_chi2:.3f}, p = {g_p:.4f}"
    )

    sparse = bool((expected < 5).any())
    if sparse:
        share = float((expected < 5).mean()) * 100
        st.warning(
            f"Ожидаемые частоты < 5 в {share:.0f}% ячеек — асимптотика χ² ненадёжна. "
            "Рекомендуется точный критерий."
        )

    st.markdown("---")
    st.markdown("#### Точные критерии")

    if ct.shape == (2, 2):
        odds, p_f = stats.fisher_exact(ct.values)
        st.markdown(
            f"**Точный критерий Фишера (2×2):** OR = {odds:.3f}, **p = {p_f:.4f}**"
        )

    use_ffh = st.checkbox(
        "Рассчитать **критерий Фишера–Фримана–Холтона** (Monte Carlo для r×c)",
        value=sparse and ct.shape != (2, 2),
        key="ffh_on",
        help="Точное расширение критерия Фишера на r×c таблицы. "
             "p-значение оценивается симуляцией таблиц с теми же маргиналами.",
    )
    if use_ffh:
        n_sim = st.select_slider(
            "Число симуляций Monte Carlo",
            options=[1000, 5000, 10000, 50000, 100000],
            value=10000,
            key="ffh_n",
        )
        with st.spinner(f"Симуляция {n_sim:,} таблиц…"):
            try:
                p_ffh, cnt = fisher_freeman_halton(ct, n_sim=n_sim)
                st.markdown(
                    f"**Fisher–Freeman–Halton** (Monte Carlo, n_sim = {n_sim:,}): "
                    f"**p = {p_ffh:.4f}**  "
                    f"<span style='color:gray'>· таблиц ≤ наблюдённой: {cnt}</span>",
                    unsafe_allow_html=True,
                )
                st.success(verdict(p_ffh, alpha_ui))
            except Exception as e:  # noqa: BLE001
                st.error(f"Ошибка расчёта FFH: {e}")

    st.markdown("---")
    st.markdown("**Итог по χ² Пирсона:**")
    st.success(verdict(p, alpha_ui))


def wilcoxon_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### Критерий Вилкоксона (знаково-ранговый)  \n"
        "*Зависимые выборки, 2 измерения, порядковые или метрические данные.*"
    )
    nums = numeric_columns(df)
    if len(nums) < 2:
        st.warning("Нужны ≥ 2 числовых столбца.")
        return
    a_col = st.selectbox("Измерение 1 (до)", nums, key="wx_a")
    b_col = st.selectbox("Измерение 2 (после)", nums, index=1, key="wx_b")
    pair = df[[a_col, b_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 2:
        st.warning("Слишком мало парных наблюдений.")
        return
    try:
        w, p = stats.wilcoxon(pair[a_col], pair[b_col])
    except ValueError as e:
        st.error(str(e))
        return
    st.dataframe(
        pd.DataFrame(
            {
                "Переменная": [a_col, b_col, "Разность"],
                "n": [len(pair)] * 3,
                "Медиана": [
                    pair[a_col].median(),
                    pair[b_col].median(),
                    (pair[a_col] - pair[b_col]).median(),
                ],
                "Среднее": [
                    round(pair[a_col].mean(), 3),
                    round(pair[b_col].mean(), 3),
                    round((pair[a_col] - pair[b_col]).mean(), 3),
                ],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown(f"**W = {w:.3f}**, **p = {p:.4f}**")
    st.success(verdict(p, alpha_ui))


def friedman_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### Критерий Фридмана  \n"
        "*Зависимые выборки, 3 и более измерений, порядковые или метрические данные.*"
    )
    nums = numeric_columns(df)
    cols = st.multiselect(
        "Столбцы измерений (≥ 3)",
        nums,
        default=nums[: min(3, len(nums))],
        key="fr_cols",
    )
    if len(cols) < 3:
        st.info("Выберите минимум 3 столбца.")
        return
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 2:
        st.warning("Слишком мало полных наблюдений.")
        return
    chi2, p = stats.friedmanchisquare(*(sub[c] for c in cols))
    summary = pd.DataFrame(
        {
            "Измерение": cols,
            "n": [len(sub)] * len(cols),
            "Медиана": [sub[c].median() for c in cols],
            "Средний ранг": [sub[cols].rank(axis=1).mean()[c] for c in cols],
        }
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.markdown(f"**χ²ʀ = {chi2:.3f}**, df = {len(cols) - 1}, **p = {p:.4f}**")
    st.success(verdict(p, alpha_ui))


def mcnemar_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### Критерий Мак-Нимара  \n"
        "*Зависимые выборки, 2 измерения, номинативные дихотомические данные (таблица 2×2).*"
    )
    cols = all_columns(df)
    a_col = st.selectbox("Измерение 1", cols, key="mc_a")
    b_col = st.selectbox("Измерение 2", cols, index=min(1, len(cols) - 1), key="mc_b")
    pair = df[[a_col, b_col]].dropna()
    ct = pd.crosstab(pair[a_col], pair[b_col])
    if ct.shape != (2, 2):
        st.warning(f"Нужна таблица 2×2. Сейчас: {ct.shape}.")
        st.dataframe(ct)
        return
    st.dataframe(ct, use_container_width=True)
    b = ct.iloc[0, 1]
    c = ct.iloc[1, 0]
    if b + c < 25:
        chi2_stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else np.nan
        p = 1 - stats.chi2.cdf(chi2_stat, df=1) if not np.isnan(chi2_stat) else np.nan
        st.markdown(f"Поправка Йейтса: **χ² = {chi2_stat:.3f}**, **p = {p:.4f}**")
    else:
        chi2_stat = (b - c) ** 2 / (b + c)
        p = 1 - stats.chi2.cdf(chi2_stat, df=1)
        st.markdown(f"**χ² = {chi2_stat:.3f}**, **p = {p:.4f}**")
    st.success(verdict(p, alpha_ui))


def ks_two_sample_block(df: pd.DataFrame) -> None:
    st.markdown(
        "### Двухвыборочный критерий Колмогорова–Смирнова  \n"
        "*Независимые выборки, проверка совпадения распределений (форма, сдвиг, разброс).*"
    )
    val_col = st.selectbox("Зависимая переменная", numeric_columns(df), key="ks_val")
    grp_col = st.selectbox("Группирующая переменная", all_columns(df), key="ks_grp")
    groups = df[grp_col].dropna().unique().tolist()
    if len(groups) < 2:
        st.warning("В группирующей переменной меньше 2 уровней.")
        return
    chosen = st.multiselect("Выберите 2 уровня", groups, default=groups[:2], key="ks_lev")
    if len(chosen) != 2:
        st.info("Выберите ровно 2 уровня.")
        return
    a = to_numeric_safe(df.loc[df[grp_col] == chosen[0], val_col])
    b = to_numeric_safe(df.loc[df[grp_col] == chosen[1], val_col])
    if len(a) < 2 or len(b) < 2:
        st.warning("Слишком мало наблюдений.")
        return
    d, p = stats.ks_2samp(a, b)
    st.dataframe(
        pd.DataFrame(
            {
                "Группа": [str(chosen[0]), str(chosen[1])],
                "n": [len(a), len(b)],
                "Медиана": [a.median(), b.median()],
                "Среднее": [round(a.mean(), 3), round(b.mean(), 3)],
                "Стд. откл.": [round(a.std(ddof=1), 3), round(b.std(ddof=1), 3)],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown(f"**D = {d:.4f}**, **p = {p:.4f}**")
    st.success(verdict(p, alpha_ui))

    # Эмпирические функции распределения
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for arr, name in [(a, str(chosen[0])), (b, str(chosen[1]))]:
        xs = np.sort(arr.values)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(xs, ys, where="post", label=f"{name} (n={len(arr)})")
    ax.set_xlabel(val_col)
    ax.set_ylabel("F(x) — эмпирическая ФР")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig, clear_figure=True)


def section_comparative(df: pd.DataFrame) -> None:
    st.title("Сравнительный анализ — непараметрические критерии")

    samples = st.radio(
        "Тип выборок",
        ["Независимые", "Зависимые (повторные измерения)"],
        horizontal=True,
    )
    scale = st.radio(
        "Шкала измерения",
        ["Порядковая / метрическая", "Номинативная"],
        horizontal=True,
    )

    st.markdown("---")

    if samples == "Независимые" and scale == "Порядковая / метрическая":
        choice = st.radio(
            "Критерий",
            [
                "U Манна–Уитни (2 группы)",
                "H Краскела–Уоллиса (3+ групп)",
                "Колмогоров–Смирнов (2 группы, сравнение распределений)",
            ],
            key="cmp_indep_choice",
        )
        if choice.startswith("U"):
            mann_whitney_block(df)
        elif choice.startswith("H"):
            kruskal_block(df)
        else:
            ks_two_sample_block(df)
    elif samples == "Независимые" and scale == "Номинативная":
        chi2_block(df)
    elif samples == "Зависимые (повторные измерения)" and scale == "Порядковая / метрическая":
        n_meas = st.radio("Количество измерений", ["2 измерения", "3 и более"], horizontal=True)
        if n_meas == "2 измерения":
            wilcoxon_block(df)
        else:
            friedman_block(df)
    else:
        mcnemar_block(df)


# ─────────────────────────────────────────────────────────────────────────────
# Раздел: Корреляционный анализ
# ─────────────────────────────────────────────────────────────────────────────
def correlation_strength(r: float) -> str:
    r = abs(r)
    if r < 0.1:
        return "связь отсутствует / очень слабая"
    if r < 0.3:
        return "слабая связь"
    if r < 0.5:
        return "умеренная связь"
    if r < 0.7:
        return "заметная связь"
    if r < 0.9:
        return "сильная (тесная) связь"
    return "очень сильная связь"


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    ct = pd.crosstab(x, y)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    k = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if k > 0 else np.nan
    return v, p, n


def section_correlation(df: pd.DataFrame) -> None:
    st.title("Корреляционный анализ")
    mode = st.radio(
        "Метод",
        [
            "Спирмен (порядковые / метрические)",
            "Пирсон (метрические, нормальное распределение)",
            "Кендалл (порядковые, малые выборки)",
            "V Крамера (номинативные)",
            "Матрица корреляций (числовые)",
        ],
    )
    st.markdown("---")

    if mode == "Матрица корреляций (числовые)":
        nums = numeric_columns(df)
        if len(nums) < 2:
            st.warning("Нужны ≥ 2 числовых столбца.")
            return
        method = st.selectbox("Метод", ["spearman", "pearson", "kendall"])
        cols = st.multiselect("Переменные", nums, default=nums)
        if len(cols) < 2:
            st.info("Выберите ≥ 2 переменных.")
            return
        corr = df[cols].apply(pd.to_numeric, errors="coerce").corr(method=method)
        st.dataframe(corr.round(3), use_container_width=True)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
        )
        st.pyplot(fig, clear_figure=True)
        return

    if mode == "V Крамера (номинативные)":
        cats = all_columns(df)
        x = st.selectbox("Переменная X", cats, key="cv_x")
        y = st.selectbox("Переменная Y", cats, index=min(1, len(cats) - 1), key="cv_y")
        if x == y:
            st.warning("Выберите разные переменные.")
            return
        v, p, n = cramers_v(df[x].dropna(), df[y].dropna())
        st.markdown(
            f"**V Крамера = {v:.3f}** (n = {n}), p = {p:.4f}  →  {correlation_strength(v)}"
        )
        st.dataframe(pd.crosstab(df[x], df[y]), use_container_width=True)
        st.success(verdict(p, alpha_ui))
        return

    # Спирмен / Пирсон / Кендалл — пара числовых
    nums = numeric_columns(df)
    if len(nums) < 2:
        st.warning("Нужны ≥ 2 числовых столбца.")
        return
    x_col = st.selectbox("Переменная X", nums, key="cor_x")
    y_col = st.selectbox("Переменная Y", nums, index=1, key="cor_y")
    pair = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 3:
        st.warning("Нужно ≥ 3 пар наблюдений.")
        return

    if mode.startswith("Спирмен"):
        r, p = stats.spearmanr(pair[x_col], pair[y_col])
        label = "ρ Спирмена"
    elif mode.startswith("Пирсон"):
        r, p = stats.pearsonr(pair[x_col], pair[y_col])
        label = "r Пирсона"
    else:
        r, p = stats.kendalltau(pair[x_col], pair[y_col])
        label = "τ Кендалла"

    st.markdown(
        f"**{label} = {r:.4f}**, n = {len(pair)}, **p = {p:.4f}**  →  "
        f"{correlation_strength(r)}"
    )
    st.success(verdict(p, alpha_ui))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pair[x_col], pair[y_col], alpha=0.7, edgecolor="black")
    if mode.startswith("Пирсон"):
        m, b = np.polyfit(pair[x_col], pair[y_col], 1)
        xs = np.linspace(pair[x_col].min(), pair[x_col].max(), 50)
        ax.plot(xs, m * xs + b, color="red", linewidth=1.5)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(alpha=0.3)
    st.pyplot(fig, clear_figure=True)


# ─────────────────────────────────────────────────────────────────────────────
# Маршрутизация
# ─────────────────────────────────────────────────────────────────────────────
if section == "Редактор данных":
    df = section_editor(df)
elif section == "Описательная статистика":
    section_descriptive(df)
elif section == "Частотный анализ":
    section_frequency(df)
elif section == "Сравнительный анализ":
    section_comparative(df)
else:
    section_correlation(df)
