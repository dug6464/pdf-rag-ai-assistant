
from pypdf import PdfReader

pdf = PdfReader("data/java_multithreading_sample.pdf")

print("Number of pages:", len(pdf.pages))

for i, page in enumerate(pdf.pages):
    print("\nPAGE:", i + 1)

    text = page.extract_text()

    if text:
        print(text)
    else:
        print("No text found on this page.")
