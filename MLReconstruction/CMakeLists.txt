set(MODULE_NAME "MLReconstruction")

if(NOT ${TF_FOUND})
  message(WARNING "No TensorFlow found. " ${MODULE_NAME}
                  " will not be build.")
  return()
endif()

message(STATUS "Adding CMake fragment for module:\t${MODULE_NAME}")

reco_add_library(${MODULE_NAME})

target_include_directories(${MODULE_NAME} PUBLIC ${TF_INCLUDE_DIR})

target_link_libraries( ${MODULE_NAME} PUBLIC  Utilities DataFormats ${ROOT_LIBRARIES} ${TF_LIBRARIES})

reco_install_targets(${MODULE_NAME})    
install(DIRECTORY config DESTINATION ${CMAKE_INSTALL_PREFIX})
install(PROGRAMS scripts/getMLModel.sh DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)

# CNN model (15 MB, not in the repository): downloaded to the resources directory by "make install"
option(DOWNLOAD_ML_MODEL "Download the CNN model to the resources directory" OFF)
if(DOWNLOAD_ML_MODEL)
  install(CODE "
    execute_process(COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/getMLModel.sh ${CMAKE_INSTALL_PREFIX}/resources
                    RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
      message(WARNING \"The CNN model was not downloaded. Run getMLModel.sh ${CMAKE_INSTALL_PREFIX}/resources\")
    endif()")
endif()
