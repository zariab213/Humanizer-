import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print('Loading AI model...')
MODEL_NAME = 'google/flan-t5-base'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
print('Model loaded!')

def humanize_text(text, style='casual'):
    styles = {
        'casual': 'Rewrite this text in a casual, conversational tone: ',
        'academic': 'Rewrite this text in formal academic style: ',
        'professional': 'Rewrite this text in professional business style: ',
    }
    prompt = styles.get(style, styles['casual']) + text
    inputs = tokenizer(prompt, return_tensors='pt', max_length=512, truncation=True)
    with torch.no_grad():
        outputs = model.generate(inputs.input_ids, max_length=500, temperature=0.7, do_sample=True, top_p=0.9)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result

with gr.Blocks(theme=gr.themes.Soft(), title='AI Text Humanizer') as demo:
    gr.Markdown('# AI Text Humanizer\nConvert AI-generated text to natural human-like writing')
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(label='Input Text', placeholder='Paste your AI-generated text here...', lines=8)
            style = gr.Dropdown(label='Writing Style', choices=['casual', 'academic', 'professional'], value='casual')
            submit_btn = gr.Button('Humanize!', variant='primary')
        with gr.Column():
            output_text = gr.Textbox(label='Humanized Text', lines=8, interactive=False)
    submit_btn.click(humanize_text, inputs=[input_text, style], outputs=output_text)

if __name__ == '__main__':
    demo.launch(share=True)
