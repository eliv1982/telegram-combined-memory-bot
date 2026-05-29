"""Сгенерировать sample DOCX и PDF для Kitchen Helper."""

from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_docs"


def write_faq_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Kitchen Helper — FAQ (RU)", level=1)
    doc.add_paragraph("Частые вопросы по работе AI-помощника на домашней кухне.")

    doc.add_paragraph("Какие ограничения есть у Kitchen Helper?")
    doc.add_paragraph(
        "Kitchen Helper не заменяет врача, диетолога или санитарного эксперта. "
        "Он даёт бытовые советы по готовке и хранению продуктов. "
        "При сомнениях в свежести продукта его лучше не использовать."
    )

    doc.add_paragraph("Что означает правило одной посуды?")
    doc.add_paragraph(
        "Правило одной посуды означает, что блюдо готовится в одной сковороде, "
        "кастрюле или форме без лишней посуды: сначала обжаривают основу, "
        "затем добавляют крупу или овощи и доводят под крышкой. "
        "Цель — меньше мытья и проще контролировать процесс на плите."
    )

    doc.add_paragraph("Как адаптировать рецепт, если нет духовки?")
    doc.add_paragraph(
        "Блюда с курицей и рисом можно готовить на плите: сковорода с крышкой "
        "или кастрюля заменяют духовку. Запекание под грилем — опционально, "
        "если духовка есть."
    )

    doc.add_paragraph("Какие продукты можно заменить, если нет молока?")
    doc.add_paragraph(
        "Молоко можно заменить водой с небольшим количеством сливочного масла, "
        "растительным молоком или разбавленной сметаной в соусах."
    )

    doc.add_paragraph("Можно ли использовать Kitchen Helper для диет по назначению врача?")
    doc.add_paragraph(
        "Нет. Для медицинских и диетологических назначений нужен специалист. "
        "Помощник подходит для бытовых кухонных вопросов и идей из ваших документов."
    )

    table = doc.add_table(rows=3, cols=2)
    table.rows[0].cells[0].text = "Продукт"
    table.rows[0].cells[1].text = "Замена"
    table.rows[1].cells[0].text = "Сливки"
    table.rows[1].cells[1].text = "Молоко + масло"
    table.rows[2].cells[0].text = "Сметана"
    table.rows[2].cells[1].text = "Йогурт / кефир"

    doc.save(path)


def write_recipe_rules_pdf(path: Path) -> None:
    from fpdf import FPDF

    font_candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    font_path = next((p for p in font_candidates if p.exists()), None)
    if font_path is None:
        raise FileNotFoundError("Не найден TTF-шрифт с поддержкой кириллицы для PDF")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.add_font("KitchenFont", "", str(font_path))
    pdf.set_font("KitchenFont", size=11)

    lines = [
        "Kitchen Helper — правила рецептов (RU)",
        "",
        "1. Сначала определить доступные продукты и технику (плита, духовка, мультиварка).",
        "2. Предлагать вариант без духовки, если пользователь не указал духовку.",
        "3. Шаги — короткие, по порядку, с указанием времени на этапе.",
        "4. Замены ингредиентов — только из базы знаний или FAQ.",
        "5. Одна посуда: по возможности готовить в одной сковороде или кастрюле.",
        "6. Не выдумывать медицинские или диетологические рекомендации.",
        "7. Код версии базы знаний: KH-RU-1.0 (см. knowledge base).",
        "",
        "Правило одной посуды: меньше мытья, проще готовка на плите.",
    ]
    width = pdf.epw
    for line in lines:
        pdf.multi_cell(width, 8, line or " ")
    pdf.output(str(path))


if __name__ == "__main__":
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    write_faq_docx(SAMPLE_DIR / "kitchen_helper_faq_ru.docx")
    write_recipe_rules_pdf(SAMPLE_DIR / "kitchen_helper_recipe_rules_ru.pdf")
    print("Sample docs generated.")
