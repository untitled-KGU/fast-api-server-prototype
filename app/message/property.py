import os
from dotenv import load_dotenv
load_dotenv() 

class RabbitMQProperty:
    def __init__(self):
        self._host = os.getenv("RABBITMQ_HOST", "localhost")
        self._port = int(os.getenv("RABBITMQ_PORT", 5672))
        self._user = os.getenv("RABBITMQ_USERNAME", "test")
        self._password = os.getenv("RABBITMQ_PASSWORD", "1234")
        self._queue = os.getenv("RABBITMQ_REQUEST_QUEUE", "analysis.request.queue")
        self._exchange = os.getenv("RABBITMQ_EXCHANGE")
        self._result_routing_key = os.getenv("RABBITMQ_RESULT_ROUTING_KEY", "analysis.result")

    @property
    def host(self) -> str: return self._host

    @property
    def port(self) -> int: return self._port

    @property
    def username(self) -> str: return self._user

    @property
    def password(self) -> str: return self._password

    @property
    def url(self) -> str:
        return f"amqp://{self._user}:{self._password}@{self._host}:{self._port}/"

    @property
    def queue_name(self) -> str: return self._queue

    @property
    def exchange_name(self) -> str: return self._exchange

    @property
    def result_routing_key(self) -> str: return self._result_routing_key


mq_property = RabbitMQProperty()