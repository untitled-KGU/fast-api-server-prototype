import asyncio
import cv2, json
import numpy as np
from aio_pika import Channel
from aio_pika.abc import AbstractIncomingMessage

from app.service.classifier import MaterialClassifier
from app.utils.storage import ImageStorage
from app.message.producer import ResultMessageProducer
from app.message.property import mq_property

class RequestMessageConsumer:
    def __init__(
        self,
        classifier: MaterialClassifier,
        storage: ImageStorage,
        producer: ResultMessageProducer,
    ):
        self.classifier = classifier
        self.storage = storage
        self.producer = producer
        self.queue_name = mq_property.queue_name 

    async def start_consuming(self, channel: Channel):
        if not self.queue_name:
            print("[MQ] RABBITMQ_REQUEST_QUEUE is not set.")
            return

        await channel.set_qos(prefetch_count=4) 
        queue = await channel.declare_queue(self.queue_name, durable=True) 
        
        await queue.consume(self.consume)
        print(f"[MQ] Consumer started on queue: {self.queue_name}")

    async def consume(self, message: AbstractIncomingMessage):
        async with message.process():
            body = message.body.decode('utf-8')
            request_id = json.loads(body)
            print(f"[MQ] Received request_id: {request_id}")

            result_data = await asyncio.to_thread(self._process_image, request_id)
            
            if result_data:
                await self.producer.publish_result(result_data)

    def _process_image(self, request_id: str) -> dict:
        img_pil = self.storage.get_origin_image(request_id)        
        if img_pil is None:
            print(f"[MQ] Image not found for {request_id}")
            return {
                "request_id": request_id,
                "count": 0,
                "detected_items": [],
                "error": "Image not found."
            }

        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        results = self.classifier.yolo.predict(source=img, conf=0.4, verbose=False)
        detected_items = []

        for result in results:
            for box in result.boxes:
                crop = self.classifier.get_padded_crop(img, box)
                if crop.size == 0: continue

                obj_name = self.classifier.yolo.names[int(box.cls[0])]
                material, prob = self.classifier.predict_material(crop, obj_name)
                filename = self.storage.save_crop(crop, request_id)

                detected_items.append({
                    "category": material,
                    "subcategory": obj_name,
                    "confidence": {
                        "object": round(float(box.conf[0]), 3),
                        "category": round(prob, 3)
                    },
                    "filename": filename
                })

        return {
            "request_id": request_id,
            "count": len(detected_items),
            "detected_items": detected_items
        }