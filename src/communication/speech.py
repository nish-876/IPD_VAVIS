import subprocess
import threading
import queue


class Speech:
    """
    Handles queued, non-blocking text-to-speech output for VAVIS.
    """

    def __init__(self):
        self.speech_queue = queue.Queue()

        self.worker = threading.Thread(
            target=self._speech_worker,
            daemon=True
        )

        self.worker.start()

    def speak(self, text):
        """
        Adds text to the speech queue.

        The main program does not wait for speech to finish.
        """

        if not text:
            return

        self.speech_queue.put(text)

    def _speech_worker(self):
        """
        Continuously processes speech requests sequentially.
        """

        while True:

            text = self.speech_queue.get()

            try:
                print("[TTS] Speaking:", text)

                command = [
                    "powershell",
                    "-Command",
                    (
                        "Add-Type -AssemblyName System.Speech; "
                        "$speaker = New-Object "
                        "System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$speaker.Speak('{text}');"
                    )
                ]

                subprocess.run(command)

                print("[TTS] Finished")

            finally:
                self.speech_queue.task_done()