from helpers.config import get_settings,Settings,settings
import os
import random
import string

class BaseController():
    def generate_random_string(self, length: int=12):
        return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))