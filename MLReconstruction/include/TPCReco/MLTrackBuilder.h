#ifndef TENSORFLOWMODEL_H
#define TENSORFLOWMODEL_H

#include <vector>
#include <cstdint>
#include <tensorflow/c/c_api.h>
#include <boost/property_tree/ptree.hpp>

#include <TVector3.h>
#include "TPCReco/CommonDefinitions.h"

class EventTPC;
class TrackSegment3D;

class TensorflowModel {
public:

    TensorflowModel(const boost::property_tree::ptree& aConfig);

    ~TensorflowModel();

    /// false if the model could not be run or gave an output of another size than outputDim
    bool run(std::shared_ptr<EventTPC> aEventTPC);
    TVector3 getBias() const { return aBias; }
    TVector3 getTangent() const { return aTangent; }

    TVector3 getVertex() const {  return aVertex;}
    TVector3 getAlphaEnd() const { return aAlphaEnd; }
    TVector3 getCarbonEnd() const { return aCarbonEnd; }

    /// Models with outputDim [1, 13]: probability of three prongs and the end of the third prong.
    /// For three prongs the alpha and carbon ends above are the ends of the first two alphas.
    bool hasThreeProngOutput() const { return output_lenght>=13; }
    double getThreeProngProbability() const { return threeProngProbability; }
    TVector3 getThirdEnd() const { return aThirdEnd; }

    bool isValid() const {
        return (graph != nullptr) && (session != nullptr) && (input.oper != nullptr) && (output.oper != nullptr);
    }

private:

    void fillMLInput(std::shared_ptr<EventTPC> eventTPC);

    bool  runML(const std::vector<float>& input_data);

    void convertOutput();

    TF_Graph* graph;
    TF_Session* session;
    TF_Output input{nullptr, 0};
    TF_Output output{nullptr, 0};
    /// optional second input run_conditions [1, 2]: gas pressure [mbar], time cell [mm]
    TF_Output conditionsInput{nullptr, 0};
    std::vector<float> runConditions{0, 0};
	boost::property_tree::ptree myConfig;
    std::vector<std::int64_t> inputDim = {};
    std::vector<std::int64_t> outputDim = {};
    std::int64_t output_lenght;
    std::vector<float> inputVec, outputVec;

    TVector3 aVertex, aAlphaEnd, aCarbonEnd, aThirdEnd;
    double threeProngProbability{0.0};
    TVector3 aBias, aTangent;
    filter_type myHitFilter{filter_type::threshold};
    bool myLogPoints{false};
};

#endif // TENSORFLOWMODEL_H