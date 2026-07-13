from PIL import Image
im = Image.open("paper/iswc/algo_note/fig1.png")
print("size:", im.size, "mode:", im.mode)
print("dpi:", im.info.get("dpi"))
print("ratio:", im.size[0] / im.size[1])
