from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
NUM_COLS = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
LABELS = {'year': 'Год выпуска', 'km_driven': 'Пробег, км',
          'mileage': 'Топливная экономичность (как в данных)',
          'engine': 'Объём двигателя, см³', 'max_power': 'Мощность, bhp',
          'fuel': 'Тип топлива', 'seller_type': 'Тип продавца',
          'transmission': 'Коробка передач', 'owner': 'Предыдущие владельцы',
          'seats': 'Количество мест'}


def prepare_features(raw, data):
    cat_cols = list(data['cat_cols'])
    required = NUM_COLS + cat_cols
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    x = raw[required].copy()
    for col in NUM_COLS + ['seats']:
        if col in ['mileage', 'engine', 'max_power']:
            x[col] = x[col].astype('string').str.split().str[0]
        x[col] = pd.to_numeric(x[col], errors='coerce')
    x = x.fillna(data['medians'])
    if x.isna().any().any():
        raise ValueError('Остались пропуски: ' + ', '.join(x.columns[x.isna().any()]))
    if not np.isfinite(x[NUM_COLS + ['seats']].to_numpy(dtype=float)).all():
        raise ValueError('Числовые признаки должны быть конечными числами.')
    for col in ['engine', 'seats']:
        x[col] = x[col].astype(int)
    enc = data['encoder']
    for col, categories in zip(cat_cols, enc.categories_):
        bad = x.loc[~x[col].isin(categories), col].unique()
        if len(bad):
            raise ValueError(f'Неизвестные категории {col}: {list(bad)}')
    values = enc.transform(x[cat_cols])
    if hasattr(values, 'toarray'):
        values = values.toarray()
    encoded = pd.DataFrame(values, columns=enc.get_feature_names_out(cat_cols), index=x.index)
    features = pd.concat([x[NUM_COLS], encoded], axis=1)
    return features.loc[:, data['feature_names']]


def predict(raw, data):
    return data['model'].predict(prepare_features(raw, data))


def main():
    import streamlit as st
    st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
    st.title('Прогнозирование стоимости автомобилей')
    st.caption('Ridge-регрессия | тестовый R²: 0,6029 | бизнес-метрика: 26,9%')
    try:
        with (BASE / 'model.pickle').open('rb') as f:
            data = pickle.load(f)
    except Exception as exc:
        st.error(f'Не удалось загрузить model.pickle: {exc}')
        st.stop()

    page = st.sidebar.radio('Раздел', ['Анализ данных', 'Прогнозирование цены', 'Коэффициенты модели'])
    if page == 'Анализ данных':
        st.header('Исследовательский анализ (EDA)')
        try:
            df = pd.read_csv(BASE / 'eda_data.csv')
        except Exception as exc:
            st.error(f'Не удалось загрузить eda_data.csv: {exc}')
            return
        a, b, c = st.columns(3)
        a.metric('Наблюдений', len(df))
        b.metric('Медианная цена', f"{df['selling_price'].median():,.0f}")
        c.metric('Медианный пробег', f"{df['km_driven'].median():,.0f} км")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(data=df, x='selling_price', bins=45, ax=ax)
        ax.set(title='Распределение цен', xlabel='Цена', ylabel='Количество')
        st.pyplot(fig); plt.close(fig)
        st.caption('Правый хвост распределения отражает наличие дорогих автомобилей.')
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        ax.set_title('Корреляции Пирсона')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df, x='transmission', y='selling_price', showfliers=False, ax=ax)
        ax.set(title='Цена по типу коробки передач', xlabel='Коробка передач', ylabel='Цена')
        st.pyplot(fig); plt.close(fig)
        st.caption('Выбросы скрыты только на диаграмме размаха. Автоматическая коробка связана с более высокой медианной ценой.')
    elif page == 'Прогнозирование цены':
        st.header('Прогноз цены')
        st.info('Цена выводится в единицах исходного датасета. Прогноз является оценкой, а не гарантированной рыночной стоимостью.')
        method = st.radio('Способ ввода', ['Ручной ввод', 'CSV-файл'])
        if method == 'Ручной ввод':
            row = {}
            with st.form('car_form'):
                left, right = st.columns(2)
                with left:
                    for col in NUM_COLS:
                        default = float(data['medians'][col])
                        if col in ['year', 'km_driven', 'engine']:
                            row[col] = st.number_input(LABELS[col], min_value=0, value=int(default), step=1)
                        else:
                            row[col] = st.number_input(LABELS[col], min_value=0.0, value=default, step=0.1)
                with right:
                    for col, categories in zip(data['cat_cols'], data['encoder'].categories_):
                        row[col] = st.selectbox(LABELS[col], options=categories.tolist())
                submitted = st.form_submit_button('Рассчитать стоимость')
            if submitted:
                try:
                    value = float(predict(pd.DataFrame([row]), data)[0])
                    st.metric('Прогнозируемая стоимость', f'{value:,.0f}')
                    if value < 0:
                        st.warning('Модель дала отрицательный прогноз. Это ограничение линейной регрессии.')
                except Exception as exc:
                    st.error(str(exc))
        else:
            cols = NUM_COLS + list(data['cat_cols'])
            st.write('Необходимые столбцы CSV:', ', '.join(cols))
            example = {c: float(data['medians'][c]) for c in NUM_COLS}
            example.update({c: v[0] for c, v in zip(data['cat_cols'], data['encoder'].categories_)})
            st.download_button('Скачать пример CSV', pd.DataFrame([example])[cols].to_csv(index=False).encode('utf-8'), 'example.csv', 'text/csv')
            upload = st.file_uploader('Загрузите CSV', type=['csv'])
            if upload is not None:
                try:
                    raw = pd.read_csv(upload)
                    if raw.empty:
                        raise ValueError('CSV-файл не содержит объектов.')
                    result = raw.copy()
                    result['predicted_price'] = predict(raw, data)
                    st.dataframe(result)
                    st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
                    if (result['predicted_price'] < 0).any():
                        st.warning('Некоторые прогнозы отрицательны. Проверьте входные данные.')
                except Exception as exc:
                    st.error(str(exc))
    else:
        st.header('Коэффициенты Ridge-регрессии')
        coefs = pd.Series(data['model'].named_steps['ridge'].coef_, index=data['feature_names']).sort_values()
        fig, ax = plt.subplots(figsize=(9, max(5, len(coefs) * 0.32)))
        ax.barh(coefs.index, coefs.values, color=['#c75d52' if v < 0 else '#397db1' for v in coefs])
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Коэффициент стандартизированного признака')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.dataframe(coefs.rename('Коэффициент').to_frame())
        st.caption('Положительный вес повышает прогноз при увеличении признака, отрицательный — снижает при прочих равных. Все признаки масштабированы; веса не доказывают причинность.')


if __name__ == '__main__':
    main()
