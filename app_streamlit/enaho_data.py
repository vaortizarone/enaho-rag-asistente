from __future__ import annotations

import json
import re
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyreadstat
import requests
import urllib3
import matplotlib.pyplot as plt

from app_streamlit.config import ENAHO_TABULAR_DIR, ensure_dirs

INEI_SPSS_BASE_URL = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/SPSS"
SUMARIA_2024 = {
    "survey": "ENAHO",
    "year": 2024,
    "period": "anual",
    "code": "966",
    "module": "34",
    "name": "Sumarias (Variables Calculadas)",
}

ENAHO_2024_CODE = "966"
ENAHO_2024_MODULES = {
    "01": "Caracteristicas de la Vivienda y del Hogar",
    "02": "Caracteristicas de los Miembros del Hogar",
    "03": "Educacion",
    "04": "Salud",
    "05": "Empleo e Ingresos",
    "07": "Gastos en Alimentos y Bebidas",
    "08": "Instituciones Beneficas",
    "09": "Mantenimiento de la Vivienda",
    "10": "Transportes y Comunicaciones",
    "11": "Servicios a la Vivienda",
    "12": "Esparcimiento, Diversion y Cultura",
    "13": "Vestido y Calzado",
    "15": "Gastos de Transferencias",
    "16": "Muebles y Enseres",
    "17": "Otros Bienes y Servicios",
    "18": "Equipamiento del Hogar",
    "22": "Produccion Agricola",
    "23": "Subproductos Agricolas",
    "24": "Produccion Forestal",
    "25": "Gastos en Actividades Agricolas y Forestales",
    "26": "Produccion Pecuaria",
    "27": "Subproductos Pecuarios",
    "28": "Gastos en Actividades Pecuarias",
    "34": "Sumarias (Variables Calculadas)",
    "37": "Programas Sociales",
    "77": "Ingresos del Trabajador Independiente",
    "78": "Bienes y Servicios de Cuidados Personales",
    "84": "Participacion Ciudadana",
    "85": "Gobernabilidad, Democracia y Transparencia",
    "1825": "Beneficiarios de Instituciones sin fines de lucro: Olla Comun",
}

DOMAIN_LABELS = {
    1: "Costa norte",
    2: "Costa centro",
    3: "Costa sur",
    4: "Sierra norte",
    5: "Sierra centro",
    6: "Sierra sur",
    7: "Selva",
    8: "Lima Metropolitana",
}

POVERTY_LABELS = {
    1: "Pobre extremo",
    2: "Pobre no extremo",
    3: "No pobre",
}

CATEGORY_LABELS = {
    "pobreza": POVERTY_LABELS,
}

DEPARTMENT_LABELS = {
    "01": "Amazonas",
    "02": "Ancash",
    "03": "Apurimac",
    "04": "Arequipa",
    "05": "Ayacucho",
    "06": "Cajamarca",
    "07": "Callao",
    "08": "Cusco",
    "09": "Huancavelica",
    "10": "Huanuco",
    "11": "Ica",
    "12": "Junin",
    "13": "La Libertad",
    "14": "Lambayeque",
    "15": "Lima",
    "16": "Loreto",
    "17": "Madre de Dios",
    "18": "Moquegua",
    "19": "Pasco",
    "20": "Piura",
    "21": "Puno",
    "22": "San Martin",
    "23": "Tacna",
    "24": "Tumbes",
    "25": "Ucayali",
}


def dataset_dir() -> Path:
    ensure_dirs()
    path = ENAHO_TABULAR_DIR / "enaho_2024_modulo34_sumaria"
    path.mkdir(parents=True, exist_ok=True)
    return path


def module_dir(module: str) -> Path:
    ensure_dirs()
    module = str(module).zfill(2) if str(module).isdigit() and int(module) < 100 else str(module)
    path = ENAHO_TABULAR_DIR / "enaho_2024_modules" / f"modulo_{module}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def module_zip_name(module: str) -> str:
    module = str(module).zfill(2) if str(module).isdigit() and int(module) < 100 else str(module)
    return f"{ENAHO_2024_CODE}-Modulo{module}.zip"


def module_url(module: str) -> str:
    return f"{INEI_SPSS_BASE_URL}/{module_zip_name(module)}"


def normalize_module(module: str | int) -> str:
    text = str(module)
    return text.zfill(2) if text.isdigit() and int(text) < 100 else text


def available_modules() -> pd.DataFrame:
    rows = []
    for module, name in ENAHO_2024_MODULES.items():
        zip_path = module_dir(module) / module_zip_name(module)
        files = find_module_files(module, extract_if_needed=False)
        rows.append(
            {
                "module": module,
                "name": name,
                "downloaded": zip_path.exists(),
                "data_files": len(files),
                "size_mb": round(zip_path.stat().st_size / 1024 / 1024, 2) if zip_path.exists() else None,
            }
        )
    return pd.DataFrame(rows)


def download_module(module: str | int, force: bool = False) -> Path:
    module = normalize_module(module)
    if module not in ENAHO_2024_MODULES:
        raise ValueError(f"Unsupported ENAHO 2024 module: {module}")
    target_dir = module_dir(module)
    zip_path = target_dir / module_zip_name(module)
    if zip_path.exists() and not force:
        return zip_path
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    response = requests.get(module_url(module), timeout=240, verify=False)
    if response.status_code == 404:
        raise FileNotFoundError(f"Module {module} is not available at {module_url(module)}")
    response.raise_for_status()
    zip_path.write_bytes(response.content)
    return zip_path


def extract_module(module: str | int, force: bool = False) -> list[Path]:
    module = normalize_module(module)
    target_dir = module_dir(module)
    marker = target_dir / "manifest.json"
    if marker.exists() and not force:
        return find_module_files(module, extract_if_needed=False)
    zip_path = download_module(module, force=force)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target_dir)
    files = find_module_files(module, extract_if_needed=False)
    marker.write_text(
        json.dumps(
            {"year": 2024, "code": ENAHO_2024_CODE, "module": module, "name": ENAHO_2024_MODULES[module], "files": [str(p.relative_to(target_dir)) for p in files]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return files


def find_module_files(module: str | int, extract_if_needed: bool = True) -> list[Path]:
    module = normalize_module(module)
    target_dir = module_dir(module)
    files = sorted(p for p in target_dir.rglob("*") if p.suffix.lower() in {".sav", ".csv", ".dta", ".dbf"})
    if not files and extract_if_needed and (target_dir / module_zip_name(module)).exists():
        files = extract_module(module, force=False)
    return files


def download_all_modules(force: bool = False) -> pd.DataFrame:
    rows = []
    for module, name in ENAHO_2024_MODULES.items():
        try:
            files = extract_module(module, force=force)
            zip_path = module_dir(module) / module_zip_name(module)
            rows.append(
                {
                    "module": module,
                    "name": name,
                    "status": "ok",
                    "size_mb": round(zip_path.stat().st_size / 1024 / 1024, 2),
                    "data_files": len(files),
                }
            )
        except Exception as exc:
            rows.append({"module": module, "name": name, "status": f"error: {exc}", "size_mb": None, "data_files": 0})
    return pd.DataFrame(rows)


def read_module_metadata(module: str | int) -> pd.DataFrame:
    files = extract_module(module)
    rows = []
    for file in files:
        if file.suffix.lower() == ".sav":
            _, meta = pyreadstat.read_sav(str(file), metadataonly=True)
            rows.append({"file": file.name, "rows": meta.number_rows, "columns": len(meta.column_names), "column_names": ", ".join(meta.column_names[:30])})
        else:
            rows.append({"file": file.name, "rows": None, "columns": None, "column_names": ""})
    return pd.DataFrame(rows)


def download_sumaria_2024(force: bool = False) -> Path:
    target_dir = dataset_dir()
    zip_path = target_dir / "966-Modulo34.zip"
    if zip_path.exists() and not force:
        return zip_path

    url = f"{INEI_SPSS_BASE_URL}/966-Modulo34.zip"
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = requests.get(url, timeout=180, verify=False)
    response.raise_for_status()
    zip_path.write_bytes(response.content)
    return zip_path


def extract_sumaria_2024(force: bool = False) -> list[Path]:
    target_dir = dataset_dir()
    marker = target_dir / "manifest.json"
    if marker.exists() and not force:
        return sorted(p for p in target_dir.rglob("*") if p.suffix.lower() in {".sav", ".csv", ".dta", ".dbf"})

    zip_path = download_sumaria_2024(force=force)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target_dir)

    files = sorted(p for p in target_dir.rglob("*") if p.suffix.lower() in {".sav", ".csv", ".dta", ".dbf"})
    marker.write_text(
        json.dumps({"dataset": SUMARIA_2024, "files": [p.name for p in files]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return files


def find_data_file() -> Path:
    files = extract_sumaria_2024()
    if not files:
        raise FileNotFoundError("No data files found after extracting ENAHO Sumaria 2024")
    preferred = [p for p in files if p.name.lower() == "sumaria-2024-12g.sav"]
    if not preferred:
        preferred = [p for p in files if p.suffix.lower() == ".sav"]
    return preferred[0] if preferred else files[0]


def resolve_usecols(data_file: Path, columns: list[str] | None) -> list[str] | None:
    if not columns or data_file.suffix.lower() not in {".sav", ".dta"}:
        return columns
    if data_file.suffix.lower() == ".sav":
        _, meta = pyreadstat.read_sav(str(data_file), metadataonly=True)
    else:
        _, meta = pyreadstat.read_dta(str(data_file), metadataonly=True)
    lookup = {str(name).lower(): name for name in meta.column_names}
    return [lookup[col.lower()] for col in columns if col.lower() in lookup]


def sumaria_variable_catalog() -> pd.DataFrame:
    data_file = find_data_file()
    _, meta = pyreadstat.read_sav(str(data_file), metadataonly=True)
    labels = meta.column_labels or [""] * len(meta.column_names)
    return pd.DataFrame(
        {
            "variable": [str(name).lower() for name in meta.column_names],
            "original_variable": meta.column_names,
            "label": [str(label or "") for label in labels],
        }
    )


def _tokens(text: str) -> set[str]:
    text = text.lower()
    text = text.translate(str.maketrans("áéíóúñ", "aeioun"))
    return {token for token in re.findall(r"[a-z0-9]+", text) if len(token) >= 3}


def search_sumaria_variables(query: str, limit: int = 12) -> pd.DataFrame:
    catalog = sumaria_variable_catalog()
    query_tokens = _tokens(query)
    domain_hints = {
        "alimento": ["alimento", "alimentos"],
        "hogar": ["hogar"],
        "dentro": ["dentro"],
        "gasto": ["gasto", "gastos"],
        "ingreso": ["ingreso", "ingresos"],
        "pobreza": ["pobreza", "pobre"],
        "factor": ["factor"],
    }
    expanded = set(query_tokens)
    for token in list(query_tokens):
        expanded.update(domain_hints.get(token, []))

    rows = []
    for _, row in catalog.iterrows():
        haystack = f"{row['variable']} {row['label']}"
        score = len(expanded & _tokens(haystack))
        if row["variable"] in expanded:
            score += 3
        haystack_norm = haystack.lower().translate(str.maketrans("áéíóúñ", "aeioun"))
        query_norm = query.lower().translate(str.maketrans("áéíóúñ", "aeioun"))
        for phrase in ["dentro del hogar", "fuera del hogar", "por departamento", "factor07", "pobreza"]:
            phrase_norm = phrase.translate(str.maketrans("áéíóúñ", "aeioun"))
            if phrase_norm in query_norm and phrase_norm in haystack_norm:
                score += 4
        if "dentro del hogar" in query_norm and "fuera del hogar" in haystack_norm:
            score -= 3
        if score:
            rows.append({**row.to_dict(), "score": score})
    if not rows:
        return catalog.head(0).assign(score=[])
    return pd.DataFrame(rows).sort_values(["score", "variable"], ascending=[False, True]).head(limit)


def load_sumaria_2024(columns: list[str] | None = None, max_rows: int | None = None) -> pd.DataFrame:
    data_file = find_data_file()
    suffix = data_file.suffix.lower()
    read_columns = resolve_usecols(data_file, columns)
    if suffix == ".sav":
        df, _ = pyreadstat.read_sav(str(data_file), usecols=read_columns, row_limit=max_rows or 0)
    elif suffix == ".dta":
        df, _ = pyreadstat.read_dta(str(data_file), usecols=read_columns, row_limit=max_rows or 0)
    elif suffix == ".csv":
        df = pd.read_csv(data_file, usecols=read_columns, nrows=max_rows)
    else:
        df = pd.read_csv(data_file, usecols=read_columns, nrows=max_rows, encoding_errors="ignore")

    df.columns = [str(col).lower() for col in df.columns]
    return df


def available_columns() -> list[str]:
    return list(load_sumaria_2024(max_rows=5).columns)


def weighted_mean(df: pd.DataFrame, value_col: str, weight_col: str | None = None) -> float:
    values = pd.to_numeric(df[value_col], errors="coerce")
    valid = values.notna()
    if weight_col and weight_col in df.columns:
        weights = pd.to_numeric(df[weight_col], errors="coerce")
        valid = valid & weights.notna() & (weights > 0)
        if valid.sum() == 0:
            return float("nan")
        return float((values[valid] * weights[valid]).sum() / weights[valid].sum())
    return float(values[valid].mean())


def summarize_numeric(variable: str, group_by: str | None = None, weight_col: str = "factor07") -> pd.DataFrame:
    cols = [variable]
    if group_by:
        cols.append(group_by)
    cols.append(weight_col)
    cols = list(dict.fromkeys(cols))
    df = load_sumaria_2024(columns=cols)
    if variable not in df.columns:
        raise KeyError(f"Variable not found: {variable}")
    if group_by and group_by in df.columns:
        rows = []
        for key, group in df.groupby(group_by, dropna=True):
            rows.append({group_by: key, f"mean_{variable}": weighted_mean(group, variable, weight_col), "n": len(group)})
        return pd.DataFrame(rows).sort_values(f"mean_{variable}", ascending=False)
    return pd.DataFrame(
        [
            {
                "variable": variable,
                "mean": weighted_mean(df, variable, weight_col),
                "median": pd.to_numeric(df[variable], errors="coerce").median(),
                "n": len(df),
            }
        ]
    )


def poverty_distribution(weight_col: str = "factor07") -> pd.DataFrame:
    df = load_sumaria_2024(columns=["pobreza", weight_col])
    df["pobreza"] = pd.to_numeric(df["pobreza"], errors="coerce")
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")
    df = df.dropna(subset=["pobreza", weight_col])
    grouped = df.groupby("pobreza")[weight_col].sum().reset_index(name="weighted_households")
    total = grouped["weighted_households"].sum()
    grouped["share"] = grouped["weighted_households"] / total
    grouped["categoria"] = grouped["pobreza"].map(POVERTY_LABELS).fillna(grouped["pobreza"].astype(str))
    return grouped[["categoria", "weighted_households", "share"]]


def mean_by_domain(variable: str = "inghog2d", weight_col: str = "factor07") -> pd.DataFrame:
    df = summarize_numeric(variable=variable, group_by="dominio", weight_col=weight_col)
    df["dominio_nombre"] = pd.to_numeric(df["dominio"], errors="coerce").map(DOMAIN_LABELS).fillna(df["dominio"].astype(str))
    value_col = f"mean_{variable}"
    return df[["dominio", "dominio_nombre", value_col, "n"]].sort_values(value_col, ascending=False)


def dataset_overview() -> dict:
    cols = ["año", "mes", "dominio", "estrato", "mieperho", "inghog2d", "gashog2d", "pobreza", "factor07"]
    df = load_sumaria_2024(columns=cols)
    return {
        "dataset": SUMARIA_2024,
        "rows": int(len(df)),
        "columns_used": cols,
        "year_min": int(pd.to_numeric(df["año"], errors="coerce").min()),
        "year_max": int(pd.to_numeric(df["año"], errors="coerce").max()),
        "domains": int(df["dominio"].nunique()),
        "mean_income": weighted_mean(df, "inghog2d", "factor07"),
        "mean_expense": weighted_mean(df, "gashog2d", "factor07"),
    }


def save_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str | None, filename: str) -> Path:
    ensure_dirs()
    base = Path(filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ENAHO_TABULAR_DIR / f"{base.stem}_{timestamp}{base.suffix}"
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = df.copy()
    ax.bar(plot_df[x_col].astype(str), plot_df[y_col])
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def generate_income_domain_chart(variable: str = "inghog2d") -> tuple[Path, pd.DataFrame]:
    df = mean_by_domain(variable=variable)
    value_col = f"mean_{variable}"
    path = save_bar_chart(
        df,
        x_col="dominio_nombre",
        y_col=value_col,
        title=None,
        filename=f"chart_{variable}_by_domain.png",
    )
    return path, df


def generate_poverty_chart() -> tuple[Path, pd.DataFrame]:
    df = poverty_distribution()
    plot_df = df.copy()
    plot_df["porcentaje"] = plot_df["share"] * 100
    path = save_bar_chart(
        plot_df,
        x_col="categoria",
        y_col="porcentaje",
        title=None,
        filename="chart_poverty_distribution.png",
    )
    return path, df


def households_by_department(weight_col: str = "factor07") -> pd.DataFrame:
    df = load_sumaria_2024(columns=["ubigeo", weight_col])
    df["ubigeo"] = df["ubigeo"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    df["department_code"] = df["ubigeo"].str[:2]
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")
    df = df.dropna(subset=["department_code", weight_col])
    grouped = df.groupby("department_code", as_index=False)[weight_col].sum()
    grouped = grouped.rename(columns={weight_col: "hogares_expandidos"})
    grouped["departamento"] = grouped["department_code"].map(DEPARTMENT_LABELS).fillna(grouped["department_code"])
    return grouped[["department_code", "departamento", "hogares_expandidos"]].sort_values("hogares_expandidos", ascending=False)


def weighted_mean_by_department(variable: str, weight_col: str = "factor07") -> pd.DataFrame:
    df = load_sumaria_2024(columns=["ubigeo", variable, weight_col])
    df["ubigeo"] = df["ubigeo"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    df["department_code"] = df["ubigeo"].str[:2]
    df[variable] = pd.to_numeric(df[variable], errors="coerce")
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")
    df = df.dropna(subset=["department_code", variable, weight_col])
    df = df[df[weight_col] > 0]
    rows = []
    for code, group in df.groupby("department_code", dropna=True):
        rows.append(
            {
                "department_code": code,
                "departamento": DEPARTMENT_LABELS.get(code, code),
                f"mean_{variable}": weighted_mean(group, variable, weight_col),
                "n": len(group),
            }
        )
    return pd.DataFrame(rows).sort_values(f"mean_{variable}", ascending=False)


def weighted_mean_by_domain(variable: str, weight_col: str = "factor07") -> pd.DataFrame:
    return mean_by_domain(variable=variable, weight_col=weight_col)


def weighted_mean_by_category(
    variable: str,
    category: str,
    weight_col: str = "factor07",
    divide_by: float | None = None,
) -> pd.DataFrame:
    variable = variable.lower()
    category = category.lower()
    df = load_sumaria_2024(columns=[category, variable, weight_col])
    df[category] = pd.to_numeric(df[category], errors="coerce")
    df[variable] = pd.to_numeric(df[variable], errors="coerce")
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")
    df = df.dropna(subset=[category, variable, weight_col])
    df = df[df[weight_col] > 0]
    if divide_by:
        df[variable] = df[variable] / divide_by
    rows = []
    labels = CATEGORY_LABELS.get(category, {})
    for key, group in df.groupby(category, dropna=True):
        key_int = int(key) if float(key).is_integer() else key
        rows.append(
            {
                category: key_int,
                "categoria": labels.get(key_int, str(key_int)),
                f"mean_{variable}": weighted_mean(group, variable, weight_col),
                "n": len(group),
            }
        )
    return pd.DataFrame(rows).sort_values(category)


def generate_department_mean_chart(variable: str, title: str | None = None) -> tuple[Path, pd.DataFrame]:
    variable = variable.lower()
    df = weighted_mean_by_department(variable)
    value_col = f"mean_{variable}"
    path = save_bar_chart(
        df,
        x_col="departamento",
        y_col=value_col,
        title=None,
        filename=f"chart_{variable}_by_department.png",
    )
    return path, df


def generate_domain_mean_chart(variable: str) -> tuple[Path, pd.DataFrame]:
    variable = variable.lower()
    df = weighted_mean_by_domain(variable)
    value_col = f"mean_{variable}"
    path = save_bar_chart(
        df,
        x_col="dominio_nombre",
        y_col=value_col,
        title=None,
        filename=f"chart_{variable}_by_domain.png",
    )
    return path, df


def generate_category_mean_chart(
    variable: str,
    category: str,
    divide_by: float | None = None,
) -> tuple[Path, pd.DataFrame]:
    variable = variable.lower()
    category = category.lower()
    df = weighted_mean_by_category(variable, category, divide_by=divide_by)
    value_col = f"mean_{variable}"
    suffix = "monthly" if divide_by else "annual"
    path = save_bar_chart(
        df,
        x_col="categoria",
        y_col=value_col,
        title=None,
        filename=f"chart_{variable}_by_{category}_{suffix}.png",
    )
    return path, df


def generate_households_department_chart() -> tuple[Path, pd.DataFrame]:
    df = households_by_department()
    path = save_bar_chart(
        df,
        x_col="departamento",
        y_col="hogares_expandidos",
        title=None,
        filename="chart_households_by_department.png",
    )
    return path, df


def generate_food_home_department_chart() -> tuple[Path, pd.DataFrame]:
    variable = "gru11hd"
    df = weighted_mean_by_department(variable)
    path = save_bar_chart(
        df,
        x_col="departamento",
        y_col=f"mean_{variable}",
        title=None,
        filename="chart_food_home_expense_by_department.png",
    )
    return path, df


if __name__ == "__main__":
    files_ = extract_sumaria_2024()
    print("files", [p.name for p in files_])
    df_ = load_sumaria_2024(max_rows=5)
    print(df_.shape)
    print(list(df_.columns)[:30])
