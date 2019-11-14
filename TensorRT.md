Немного из разбирательства с тензорРТ
1) Ссылка на примеры + инструкцию по установке: https://github.com/tensorflow/tensorrt/tree/master/tftrt/examples/object_detection
2) Все смогло запуститься только из докер-контейнера с предустановленным tensorflow и nvidia библиотеками

# Работа на примере из image-classification:

nvidia-docker run -it --ulimit memlock=-1 --ulimit stack=67108864 nvcr.io/nvidia/tensorflow:19.06-py3

cd /workspace/nvidia-examples/tensorrt/tftrt/examples/image-classification
./install_dependencies.sh
cd ../third_party/models
export PYTHONPATH="$PYTHONPATH:$PWD"
cd /workspace/nvidia-examples/tensorrt/tftrt/examples/image-classification


python image_classification.py --model resnet_v1_50 --use_trt --precision FP16 --mode benchmark --use_synthetic --num_iterations 100

--------------------------------------------------
# Работа на примере object-detection

nvidia-docker run -it --ulimit memlock=-1 --ulimit stack=67108864 -v /home/icebergdev/converting/:/converting nvcr.io/nvidia/tensorflow:19.06-py3


cd /workspace/nvidia-examples/tensorrt/tftrt/examples/object_detection

копируем файл testing_standalone в нужную папку

cp -i /converting/testing_standalone.py /workspace/nvidia-examples/tensorrt/tftrt/examples/object_detection/testing_standalone.py

./install_dependencies.sh

python testing_standalone.py

скопируем обратно:
cp -i /workspace/nvidia-examples/tensorrt/tftrt/examples/object_detection/models_output/object_detection_optim.pb /converting/object_detection_optim.pb