import nemo.collections.asr as nemo_asr

def main():

    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet_realtime_eou_120m-v1")

    output = asr_model.transcribe(['2086-149220-0033.wav'])
    print(output[0].text)

if __name__ == "__main__":
    main()