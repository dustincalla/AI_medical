from D804_PA_Model_Chest import *
from D804_PA_Optimization_Chest import *
from seperate_brain_data import *
from D804_PA_Brain_model import *
from D804_PA_Optimization_Brain_model import *
from cleanPic import *

def get_chest_xray():
    chest_xray_path = r"AI_medical\chest_xray"
    #chest_xray_path = r"AI_medical\chest_mini"
    return chest_xray_path 

def set_result_path():
    result_path = r"AI_medical\cleaned_chest_xray"
    return result_path

def chest_train_data():
    chest_xray_path = r"AI_medical\chest_xray\train"           ## RAW
    return chest_xray_path

def chest_train_data_optimized():
    chest_xray_path = r"AI_medical\cleaned_chest_xray\train"  ## clean
    return chest_xray_path

def chest_validate_data():
    chest_xray_path = r"AI_medical\chest_xray\val"             ## RAW
    return chest_xray_path

def chest_validate_data_optimized():
    chest_xray_path = r"AI_medical\cleaned_chest_xray\val"   ## clean
    return chest_xray_path

def chest_test_data():
    chest_xray_path = r"AI_medical\chest_xray\test"             ## RAW
    return chest_xray_path

def chest_test_data_optimized():
    chest_xray_path = r"AI_medical\cleaned_chest_xray\test"   ## clean
    return chest_xray_path

def get_chest_AI_model():
    model_path = r"AI_medical\chest_xray_model.keras"
    return model_path

def get_chest_Optimization_AI_model():
    model_path = r"AI_medical\chest_xray_Optimization_model.keras"
    return model_path

def get_brain_train_data():
    brain_train_data_path = r"AI_medical\Brain_Data"
    return brain_train_data_path

def get_base_path():
    base_path = r"Z:\Software_projects\master_class\d804-Advanced AI for Computer Scientists"
    return base_path

def get_brain_seperated_data():
    model_path = r"AI_medical\Brain_data_seperated"
    return model_path

def get_brain_seperated_data_train():
    model_path = r"AI_medical\Brain_data_seperated\train"
    return model_path

def get_Optimization_brain_seperated_data_train():
    model_path = r"AI_medical\cleaned_brain_data\train"
    return model_path

def get_brain_seperated_data_validate():
    model_path = r"AI_medical\Brain_data_seperated\val"
    return model_path

def get_Optimization_brain_seperated_data_val():
    model_path = r"AI_medical\cleaned_brain_data\val"
    return model_path

def get_brain_seperated_data_test():
    model_path = r"AI_medical\Brain_data_seperated\test"
    return model_path

def get_Optimization_brain_seperated_data_test():
    model_path = r"AI_medical\cleaned_brain_data\test"
    return model_path

def get_brain_AI_model():
    model_path = r"AI_medical\brain_model.keras"
    return model_path

def get_Optimization_brain_AI_model():
    model_path = r"AI_medical\brain_Optimization_model.keras"
    return model_path

def get_brain_Optimization_AI_model():
    model_path = r"AI_medical\brain_Optimization_model.keras"
    return model_path

def set_brain_result_path():
    result_path = r"AI_medical\cleaned_brain_data"
    return result_path

def main():
    
    get_chest_xray_path = get_chest_xray()
    set_result_path_value_chest = set_result_path()

    chest_train_test_data_path = chest_test_data()
    chest_train_validate_data_path = chest_validate_data()

    cleanPic_instance = cleanPic(get_chest_xray_path , set_result_path_value_chest, separate_file=True)
    cleanPic_instance.process_data()


    generate_chest_model_instance = D804_PA_Model_Chest(chest_train_test_data_path)
    
    generate_chest_model_instance.generate_model()

    
    chest_AI_model_path = get_chest_AI_model()
    
  

    generate_chest_model_instance.validate_images( chest_train_validate_data_path , chest_AI_model_path) 


    chest_train_test_data_path = chest_train_test_data()
    generate_chest_model_instance.perdict_and_evaluate(chest_train_test_data_path, chest_AI_model_path)


    """
    Optimization steps AI model generation and evaluation using the cleaned dataset.
    """
    chest_train_data_optimized_path = chest_train_data_optimized()
    chest_validate_data_optimized_path = chest_validate_data_optimized()
    chest_test_data_optimized_path = chest_test_data_optimized()
    
    generate_chest_Optimization_model_instance = D804_PA_Optimization_Chest(chest_train_data_optimized_path)

    generate_chest_Optimization_model_instance.generate_model()
   
    get_chest_Optimization_AI_model_path = get_chest_Optimization_AI_model()
    generate_chest_Optimization_model_instance.validate_images( chest_validate_data_optimized_path , get_chest_Optimization_AI_model_path) 

    generate_chest_Optimization_model_instance.perdict_and_evaluate(chest_test_data_optimized_path, get_chest_Optimization_AI_model_path)


    """
    Brain model generation and evaluation using the raw dataset.
    """
    seperate_brain_data_instance = seperate_brain_data(get_brain_train_data(), get_base_path())
    seperate_brain_data_instance.separate_data(get_brain_train_data())

    brain_model_instance = D804_PA_Brain_model(get_brain_seperated_data_train())
    brain_model_instance.generate_model()
    brain_model_instance.validate_images(get_brain_seperated_data_validate(), get_brain_AI_model())
    brain_model_instance.perdict_and_evaluate(get_brain_seperated_data_test(), get_brain_AI_model())
    brain_model_instance.detect_and_save_probabilistic_boxes( get_brain_seperated_data_test(),get_brain_AI_model(), set_brain_result_path())


    cleanPic_instance = cleanPic(get_brain_seperated_data() , set_brain_result_path(), separate_file=True)
    cleanPic_instance.process_data()

    brain_model_instance_optimized = D804_PA_Optimization_Brain_model(get_Optimization_brain_seperated_data_train())
    brain_model_instance_optimized.generate_model()
    brain_model_instance_optimized.validate_images(get_Optimization_brain_seperated_data_val(), get_Optimization_brain_AI_model())
    brain_model_instance_optimized.perdict_and_evaluate(get_Optimization_brain_seperated_data_test(), get_Optimization_brain_AI_model())  
    brain_model_instance_optimized.detect_and_save_probabilistic_boxes(get_Optimization_brain_seperated_data_test(), get_Optimization_brain_AI_model(),set_brain_result_path())




main()
