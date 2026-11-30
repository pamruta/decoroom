import spaces

import torch
import gradio as gr

from diffusers import StableDiffusionXLPipeline

# specify which stable-diffusion model
model_id = "stabilityai/stable-diffusion-xl-base-1.0"

# load model
pipe = StableDiffusionXLPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16",
)

pipe = pipe.to("cuda")

# add room specific furniture items and accents
def add_furniture(room_type, prompt):
    match room_type:
        case "Living Room":
            prompt += " decorated with indoor plants and furniture items like sofa, center table, curtains, pendant light or floor lamp, carpet, wall paper or wall panels etc props"
        case "Bedroom":
            prompt += " decorated with indoor plants and furniture items like bed, arm chair, side table, walk-in closet or wardrobe, curtains, pendant light or table lamp, carpet, rug or wooden floor, wall paper or wall panels etc props"
        case "Office":
            prompt += " decorated with indoor plants and furniture items like office desk or computer table, chair, bookshelf, wooden floor etc props"
        case "Kitchen":
            prompt += " decorated with granite marble counter top, kitchen cabinets, crockery unit, breakfast island, appliances like oven, fridge, gas stove or cooktop, chimney etc"
        case "Bathroom":
            prompt += " decorated with glossy designer marble tilework, walk-in shower area, mirror, vanity unit, wash basin etc"
    return prompt

# design room decor as per the selected style and color theme
@spaces.GPU(duration=60)
def design(room_style, room_type, color_scheme):

  # describe things to avoid during generation process
  negative_prompt = "blurry, distorted, flashy gaudy colors, clutter"

  # generate text description
  prompt = "photorealistic, high quality " + room_style + " style " + room_type + ", using soft color tones and mild shades of " + color_scheme + " and white"
  prompt = add_furniture(room_style, prompt)

  return pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    strength = 0.75,
    width=512,
    height=512
  ).images[0]

# css style
css = """
button.primary {
    background-color: #4682b4 !important;
    border-color: #c0c0c0 !important;
    color: #ffffff !important;
}

h1, h2 {
    font-family: cursive !important;
    color: #708090 !important;
}
"""

# user-interface

image_gallery = []
for k in range(1, 41):
    image_gallery.append("gallery/" + str(k) + ".jpg")

sample_image = "sample.jpg"
with gr.Blocks(css=css) as demo:
    gr.Interface(
        fn=design,
        inputs=[
            gr.Dropdown(
                choices=["Bohemian", "Eclectic", "Modern", "Nordic", "Scandinavian", "Tropical", "Victorian"],
                value="Bohemian",
                label="Room Style"),
            gr.Dropdown(
                choices=["Living Room", "Bedroom", "Kitchen", "Office", "Bathroom"],
                value="Living Room",
                label="Room Type"),
            gr.Dropdown(
                choices=["Blue", "Peach", "Pink", "Purple", "Turquoise", "Brown", "Grey"],
                value="Blue",
                label="Color Choice")
        ],
        outputs=gr.Image(label="room design", value=sample_image),
        title="Room Decor",
        flagging_mode='never',
    )

    gr.Markdown("## Design Gallery ")
    gr.Gallery(value = image_gallery, rows=10, columns = 4, 
        label = "Gallery", height="auto")

if __name__ == "__main__":
    demo.launch()