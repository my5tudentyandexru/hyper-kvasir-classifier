> ⚠️ **Disclaimer:**  
> The outputs of this project — including the trained model, source code, and web interface are provided **strictly for educational and research purposes only**. They are not a medical device or any other final product or service, have not undergone any testing like clinical validation, and **must not be used in real Production, for example in medical diagnosis or decision making**.

> ⚠️ **Отказ от ответственности:**  
> Результаты проекта, включая обученную модель, программынй код и веб-интерфейс, предназначены **исключительно для образовательных и исследовательских целей**. Они не являются медицинским изделием либо другим конечным продуктом или услугой, не проходили различные испытания, в том числе клинические и **не могут использоваться для решения реальных задач, например, постановки диагноза или принятия врачебных решений**.

## 🚀 Обзор проекта Hyper-Kvasir Classifier (ResNet-18)
Учебно-исследовательский проект по классификации эндоскопических изображений желудочно-кишечного тракта (ЖКТ) с использованием глубокого обучения на основе модели ResNet-18. В работе исследуется применение методов Transfer Learning и полу-супервизорного обучения (Pseudo-labeling) для задачи мультиклассовой классификации (23 класса). 

**Этапы исследования:**
1. **Baseline (Linear Probing):** Обучение только классификатора поверх замороженного backbone (Точность: 83.08%).
2. **Fine-tuning:** Разморозка `layer4` и адаптация признаков к медицинским снимкам (Точность: 88.08%).
3. **Pseudo-labeling:** Использование неразмеченных данных для борьбы с переобучением (Точность: **88.74%**).

## 📦 Данные
Проект использует открытый датасет **Hyper-Kvasir**
Данные анонимизированы и не содержат персональной информации.

## 🌐 Интерактивная документация (Jupyter Book)
Полное описание исследования, анализ этапов и графики доступны [в книге](https://mystudentml.github.io/hyper-kvasir-classifier/book/intro.html).

## 📂 Структура проекта
Проект имеет модульную структуру. Исходный код находится в папке `src/`, а исходники для Jupyter Book (ноутбуки и разметка) — в папке `book/`. Полная структура файлов и папок доступна в файлах репозитория.

## 🛠️ Используемая локальная конфигурация для проекта
1. OS: MS Windows 11
2. IDE: MS Visual Studio Code
3. GPU: RTX 5070 Ti (16 GB)
4. CPU: AMD Ryzen7 9800x3d

## 🛠️ Локальный запуск
1. Клонируйте репозиторий: `git clone [URL]`
2. Установите зависимости: `pip install -r requirements.txt`  
   * Проект на локальном ПК с NVIDIA RTX использует PyTorch 2.11, который официально поддерживает Python 3.10–3.14.
   * Поскольку на Python 3.14.7 стандартная установка через pip может не подхватить CUDA-сборку, для GPU NVIDIA RTX используйте `requirements-cuda.txt`
3. Разместите данные в папке `data/` .

Для локального запуска скачайте данные  
🔗 [Изображения для обучения и валидации](https://huggingface.co/datasets/SimulaMet-HOST/HyperKvasir/tree/main)  
🔗 [Cкрипты для работы с датасетом и официальные разбиения (5-fold split)](https://github.com/simula/hyper-kvasir) 
 и разместите их в папке `data/` (которая исключена из Git через `.gitignore`). Ожидаемая структура папки данных:
* `data/hyper-kvasir-labeled-images/` — размеченные изображения.
* `data/hyper-kvasir-unlabeled-images/` — неразмеченные изображения.
* `data/hyper-kvasir-master/official_splits/5_fold_split.csv` — официальное разбиение.

## ⚖️ Лицензии
* **Проекта:** [MIT License](LICENSE).  
* **Данные (Hyper-Kvasir):** [LICENSE.md](https://github.com/simula/hyper-kvasir/blob/master/LICENSE.md).  
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).  
* **Библиография:** Ссылки на оригинальные статьи находятся в [`book/references.md`](/book/references.md).