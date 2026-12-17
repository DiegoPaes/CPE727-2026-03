import os
import cv2
import numpy as np
from PIL import Image


def obtener_nombre_archivo(ruta_carpeta):
    # Obtiene todos los elementos y filtra solo los que son archivos
    lista_archivos = [
        archivo for archivo in os.listdir(ruta_carpeta)
        if os.path.isfile(os.path.join(ruta_carpeta, archivo))
    ]
    return lista_archivos

def center_crop(image_path, output_path, target_width, target_height):
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size
        # Verificar que el tamaño de corte no supere la imagen original
        if target_width > orig_width or target_height > orig_height:
            raise ValueError("Las dimensiones del recortes son mayores a las de la imagen original.")
        # Calcular las coordenadas del cuadro central (left, upper, right, lower)
        left = (orig_width - target_width) // 2
        top = (orig_height - target_height) // 2
        right = left + target_width
        bottom = top + target_height
        # Recortar la imagen
        cropped_img = img.crop((left, top, right, bottom))
        # Guardar sin pérdida de calidad por compresión o submuestreo de color
        cropped_img.save(output_path, quality=100, subsampling=0)

def resize_image(image_path, output_path, new_width, new_height):
    with Image.open(image_path) as img:
        # Asegurar el espacio de color RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        # Redimensionar aplicando el algoritmo Lanczos (alta precisión de interpolación)
        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        # Guardar con parámetros de máxima preservación
        resized_img.save(
            output_path,
            format='JPEG',
            quality=100,       # Elimina compresión agresiva
            subsampling=0,     # Mantiene resolución original de color (desactiva chroma subsampling)
            optimize=True      # Optimiza la tabla Huffman sin perder calidad
        )


DIRETORIO_BASE = "E:/_imagens/"
DIRETORIO_IMAGENS = DIRETORIO_BASE + "original_validation/"
DIRETORIO_IMAGENS_CROP = DIRETORIO_BASE + "original_validation_crop/"

lista_archivos = obtener_nombre_archivo(DIRETORIO_IMAGENS)

for archivo in lista_archivos:
    DIRETORIO_ARCHIVO_ORIGINAL= DIRETORIO_IMAGENS + archivo
    DIRETORIO_ARCHIVO_DESTINO = DIRETORIO_IMAGENS_CROP + archivo
    center_crop(image_path=DIRETORIO_ARCHIVO_ORIGINAL,
                output_path=DIRETORIO_ARCHIVO_DESTINO,
                target_width=448,
                target_height=448
                )
    