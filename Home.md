Literature Review
G54REM Coursework 2
Leo Naylor 
psxln1@nottingham.ac.uk
4311707
14/05/2018
Contents
1. Abstract
2. Thesis
3. Diachronic analysis of Dex­Net project iterations
3.1. Salient features
3.2. Problem definitions
3.3. Model Performance
3.4. Generalisation
3.5. Discussion and Future Work
3.6. Current ‘state­of­the­art’
4. Wider Literature Survey
4.1. Thematic Deconstruction
4.2. Recurrent Thematic Areas
4.3. CCLP Supra Categories
4.4. Research Titles / Alluvial Diagram
5. Agent Architecture
5.1. Belief Space Planning Assuming Maximum Likelihood Observations
6. Data Representation
6.1. Visualizing Data Using t­SNE7. Fuzzy Logic
7.1. An Adaptive Fuzzy Sliding­Mode Controller for a Robotic Arm
8. Imaging
8.1. Medical Imaging and Augmented Reality 
8.1.1.Statistics of Pose and Shape in Multi­object Complexes Using Principal Geodesic 
Analysis
8.1.2.Multi­scale Voxel­Based Morphometry via Weighted Spherical Harmonic 
Representation
9. Machine Learning
9.1. Deep Residual Learning for Image Recognition
10. Results
11. Conclusion
12. Bibliography
12.5 Appendix1. Abstract
Dex­Net, its accompanying papers and Git repositories are analysed and evaluated. 
Supplementary approaches for increasing robustness of robotic grasps drawing on 
disparate fields are summarised and compared. The literature is gathered with view to 
developing an end system tailored to mechanical­industrial contexts. 
2. Thesis
Grasp Quality Convolutional Neural Networks with point clouds and deep learned 
datasets have proven to be a highly accurate, reliable approach to the problem of 
versatile robotic grasping of novel objects. Occlusions and complex scenes, however, still 
appear to be an unsolved algorithmic problem requiring interdisciplinary research to 
see progress. Drawing on a wide array of complementary research, a basis for extension 
of existing software approaches for this task is formulated.
3. Dex­Net Project Overview
 Dex­Net 1.0: A Cloud­Based Network of 3D Objects for Robust Grasp Planning 
Using a Multi­Armed Bandit Model with Correlated Rewards
 Dex­Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds 
and analytic Grasp Metrics (additional supplementary release statement 1 )
 Dex­Net 3.0 Contrast Targets in Point Clouds using a New Analytic Model and 
Deep Learning
 [Dex­Net 4.0] Learning Deep Policies for Robot Bin Picking by Simulating 
Robust Grasping Sequences
3.1 Salient Features
Dex­Net on large has been a promising venture. It was created by Jeff Mahler and Prof. Ken 
Goldberg and is currently maintained by the Berkeley AUTOLAB. To summarise, it draws 
together code, datasets and algorithms for “generating datasets of synthetic point clouds, robot 
parallel­jaw grasps and metrics of grasp robustness based on physics for thousands of 3D object 
models to train machine learning­based methods to ...develop highly reliable robot grasping 
across a wide variety of rigid objects.” 2
Dex­Net 1.0
The first Dex­Net paper introduced a dataset and associated algorithm “to study the scaling 
effects of Big Data and Cloud Computation on robust grasp planning.” 3   It Includes a Multi­
Armed Bandit model with rewards and learned grasps in conjunction with 3D object model sets 
1 Releasing the Dexterity Network (Dex­Net) 2.0 Dataset for Deep Grasping 2017, 
https://arxiv.org/pdf/1703.09312.pdf
2   https://berkeleyautomation.github.io/dex­net/
3 Mahler & Goldberg (2016). (10000 unique) and 2.5 million parallel jaw grasps. Jaw grasps have estimates of probability of 
force closure under uncertainty in object and gripper pose and friction. 4
CNNs are introduced as ‘Multi­View Convolutional Neural Networks’ (MV­CNNs). 
Classification is used as a similarity metric between objects and the Google Cloud Platform is 
utilised to parallel process across 1500 virtual cores, giving a claimed runtime reduction to 
three orders of magnitude. 5
The MAB model algorithm is based on Continuous Correlated Beta Processes which is an 
efficient model for predicting belief distribution on grasp quality from the prior data. 6
Dex­Net 2.0
In the second publication aims shift to reduction of data collection time for deep learning grasp 
plans. Trained with an increased data set (6.7 million point clouds, grasps and analytic grasp 
metrics ­note the shift in terminology), generated via 3D modelling. New data (Dex­Net 2.0) is 
used to train Grasp Quality Convolutional Neural Network (GQ­CNN), a model that rapidly 
predicts the probability of success of grasps from depth images. Grasps are specified as planar 
position, angle, and depth of a gripper relative to RGB­D sensor. 7
Experimental trials were on an ABB YuMi comparing grasp plans on objects in isolation. In 
summary the results showed that a GQ­CNN trained with synthetic data could ‘plan’ a grasp in 
0.8 seconds, achieving a 93% success rate on eight unencountered objects with ‘adversarial 
geometry’. 8  This is noted to be three times faster than registering point clouds to a precomputed
dataset of objects and indexing grasps. On ten objects a 99% precision was achieved using a 
dataset of forty household objects.
Dex­Net 3.0
Explores the application of end effectors as a preferable choice over grasping techniques. The 
benefits of vacuum suction are described as: simplicity (single point of contact), ability to target 
a planar surface, computability of external gravity wrench in conjunction with quality of seal 
between suction cup and target surface.
Learning Deep Policies for Robot Bin Picking by Simulating Robust Grasping 
Sequences
Focusing on the task of ‘bin picking’ (picking a distinct object from an unsorted heap), and 
sequentially depositing items in a separate container; this iteration of Dex­Net, its ancillary 
4   Ibid
5   Ibid
6   Ibid
7   Mahler & Goldberg (2017). Dex­net 2.0: Deep learning to plan robust grasps with synthetic point clouds 
and analytic    grasp metrics. arXiv preprint arXiv:1703.09312.
8   Ibidsoftware and data­sets represents the latest stage in the research project. Following on from the
prior techniques e.g. CNNs we see the introduction of a discrete­time Partially Observable 
Markov Decision Process that specifies “states of the heap, point­cloud observations, and 
rewards.” 9
Machine learning is performed by algorithmic supervision using full state information in order 
to “optimise for the most robust collision­free grasp in a forward simulator based on pybullet to 
model dynamic object­object interactions and robust wrench space analysis from the Dexterity 
Network (Dex­Net) to model quasi­static contact between the gripper and object.” 10  A GQ­CNN 
enumerated 2.1 classifies the supervisor actions on 10,000 trials with noise­injection. Further to
this 2192 physical trials were performed on the same hardware with 94% success rate (defined 
as the percentage of grasp attempts able to move object to the packing box) and 96% precision 
on heaps of 5­10 objects. Although accurate, it does take upwards of three minutes for any more 
than ten objects to be cleared. This is experimental research: erudite though it may be, when 
compared to the performance of a human being or specialised industrial machine the 
performance is hampered by its computational inefficiencies.
3.2 Problem Definitions
The table below provides a basic overview of the general structure of each research phase in the 
project entire. 
Table 1
Version Definitions and Problem Statements Introduced
Dex­Net 1.0 1. Grasp and object parametrisation
2. Sources of uncertainty
3. Contact Model
4. Quality Metric
5. Objective
Dex­Net 2.0
1. Assumptions
2. Definitions: states, grasps, point­clouds, robust analytic 
grasp metrics
3. Objective
Dex­Net 3.0 11
Learning Deep Policies for 
Robot Bin Picking by 
Simulating Robust Grasping 
1. Goal (learn a policy that takes as input point clouds from 
an overhead depth camera and outputs a robust grasp, or 
gripper pose to remove an object from the heap with a 
9 Mahler & Goldberg (2017). Learning deep policies for robot bin picking by simulating robust grasping 
sequences. In Conference on Robot Learning, pp. 515­524.
10   Ibid
11 Not relevant (suction grasping unavailable).Sequences
confidence value)
2. Assumptions
3. POMDP Model (initial state distribution, states, actions, 
observations, rewards, next state distribution, observation 
distribution
4. Policy
5. Objective
3.3 Model Performance
Refer to fig.1 (overleaf) for results on five bin picking policies (benchmark N = f5; 10g test 
objects from the Basic subset for 20 and 10 trials, respectively) performance measured on heap 
size and objects matching simulator assumptions.
Policies compared:
1. Force Closure (random planar force grasp, friction coefficient = 0:8)
2. Dex­Net 2.0. Ranks grasps using the GQ­CNN trained on Dex­Net
3. Dex­Net 2.1 ( = 0:1; = 0:5; = 0:9), ranked grasps (Fine­tuned) classifier for varying levels of 
noise injection in the training dataset. The Dex­Net 2.1 ( = 0:9) variant performed best 
across all metrics. Better performance over other noise levels plausibly due to training data 
being skewed negatively (predicts grasp failure when uncertain).
Figure 13.4 Generalisation
Dex­Net 2.1 = 0:9 policy trialled on larger heaps (N = f10; 20g, 50 objects for 5 independent 
trials) evaluating generalization to piles of novel objects not met in simulation ­results detailed 
in Figure 1. While performance decreases across all categories, the = 0:9 policy betters Dex­Net 
2.0 and antipodal baseline across all metrics. Heap size is determined more performance 
inhibiting than object deformability. Factors inducing fails were collisions between grippers and
objects, and thin curved profiles (adversarial geometry).
3.5 Discussion and Future Work
Policies trained using behaviour cloning and high levels of noise injection (90% probability of 
selecting a random action) have the highest performance across metrics when carried out 
robotically. Conservative policies favouring false negatives over false positives may transfer 
better from simulation to reality. Hierarchical policies for bin picking are cited as requiring 
development in future work. 12
3.6 Current state­of­the­art
Key features of the latest Dex­Net project iteration are CNNs, POMDPs, synthetic demos via 
algorithmic supervision for imitation learning, optimisation based on dynamic modelling of 
object interactions and GQCNN learning (10000 entry data­set of roll­outs in simulation). The 
paper explicitly contributes uncertainty modelling during dataset generation, enhancing policy 
for a single viewpoint and outlines experimental evaluations. Over 2192 physical trials on an 
ABB YuMi with 50 novel objects a 94% success rate was achieved with 96% precision. The time 
taken for a 5­10 object heap was approximately 3 minutes. The paper notes few false positives 
during experimentation.[5]
The challenges identified in the current research are:
1. Partially obscured objects or obstacles prevent singular object perception
2. Disorganisation is compounded by sensor noise, obstruction of occlusion
2.2 A priori inference impossible via point cloud learning
3. Time cost of physical data collection (in acquisition of clean or voluminous data)
4. Synthetic training necessitates multiple scene viewpoints to be robust (datasets= grasps, 
point clouds labelled using geometric conditions e.g. grasp stability/antipodality)
In its current state the simulation in the software package can be summarised in three stages:
12 Mahler & Goldberg (2017). Dex-net 2.0: Deep learning to plan robust grasps with synthetic point clouds and analytic
grasp metrics. arXiv preprint arXiv:1703.09312.1. Initial state distribution Po is sampled via uniform sampling of m 3D CAD models and 
dropping into randomised poses in pybullet. xt = state (of objects/poses in heap)
2. Generation of demos of robotic­grasp using algorithmic supervisor * from Dex­Net 2.0, 
indexing the most robust grasps from pre­planned database using full­state knowledge
3. Aggregation of point cloud observations and rewards
3.1 Labelled dataset for training a policy that classifies supervisor actions on partial 
observations using imitation learning
3.2 Pre­processing of training data via point cloud transformation/alignment/Centrepoint 
calibration/axis­pixel relationships
The POMDP model specified as a tuple (X , U, Y, R,  ρ 0, p, q) (paraphrased in appendix 2).
[space left blank]4. Wider Literature Survey 
4.1 Thematic Deconstruction
In surveying over 300 publications directly related to the research area, 50 were selected for 
thematic prominence across fields and relevance to this particular research problem, it was 
possible to de­construct literature into a set of key recurrent thematic areas.
4.2 Recurrent Thematic Areas 13
 Agent Architecture
­Papers focused on robotic control and, reasoning and belief using agent architectures
 Data Representation
­Visualisation and analysis of abstract data­sets in high­dimensional space
 Fuzzy Logic
­Robotic control systems implementing fuzzy inference
 Grasp Planning
­Applied robotics or studies and experiments directly relating to practical robotics in the
context of grasping
 Imaging
­Computer imaging techniques for compression, dimensional reduction and visual 
correspondence
 Inverse Kinematics
­Mathematical process of recovering the movements of an object in the world from some 
other data
 Machine Learning
­CNN, NEAT, and ML domain specific theory
 Object Analysis
­Object or target specific analysis pertaining specifically to morphological 
interpretations in geometric or spatial terms
 Occlusion
­Research considering obscuration of targets or images, quasi­observable scenarios, 
inferred reconstructive techniques and strategies for adversarial conditions
 POMDPs
­Partially observable Markov decision processes and action in stochastic domains
 Psychology
­Clinical studies of human interpretation of patterns, objects and general environmental
epistemology
13 [Please note that certain of these sources were omitted from the body of review due to the length 
constraint of the exercise but would have been included in a longer publication.] 4.3 CCLP Supra Categories
Further to the above thematic reductions the following four topics emerge as over­arching 
categories encompassing the above and transcending their delineation.
 Compression e.g. reduction of data and performance optimisation
 Control
 Learning
 Perception e.g. of similarity, shape­inference, object analysis etc.
CCLP absorbs voluminous interdisciplinary research in a highly active field. Emphasis has 
been given to those areas providing greatest contribution to current state of the art and 
experimental performance in robotic grasping. Categorical methods allow incorporation of 
disparate areas somewhat abstract from the main field but most likely to provide contributory 
understanding to an engineered problem response within a structured framework. This 
observation will be axiomatic in my project planning.
[space left blank]4.4 Research Titles / Alluvial Diagram
Figure 2 n.b. please see additional file for higher resolution
In representing the research pool as per fig.3, we may note where the bulk of contributory 
information is being drawn from via topic and category e.g. Grasp Planning and Perception 
currently dominate the literature landscape in terms of contribution. Interestingly, this also 
shows us deeper connections such as Perception being comprised mainly of Occlusion and 
Object Analysis. On a subtler level, Grasp Planning being linked to all fields, but Perception 
could indicate that bridging is required between these supra­categories in order to synthesise 
progressions made in either area of scientific­enquiry.
Charting the flow of information enables scalar visualisation via nodes (refer to key), and hence 
identifies the substance of each interdisciplinary area and its precedence within the concerted 
effort of the whole; giving some estimation of suitable time allocation. 
5. Agent Architecture
Platt Jr, Robert, et al. "Belief space planning assuming maximum likelihood 
observations." (2010).
With even severely reductive dimensional approximations in ‘belief­state­distributions’ 
necessitating planning in dimensions greater than the original state space, partially observable 
environment control problems are critical to robotics and mechatronics.
“All robots ultimately perceive the world through limited and imperfect sensors. A 
number of powerful tools exist for planning and control of high­dimensional non­linear 
under­actuated systems, in particular, we use linear quadratic regulation (LQR) to calculate belief space policies based on a local linearization of the belief space 
dynamics.” 14
The paper’s contribution is recasting belief space planning so that conventional control 
techniques are applicable. Enabling policy discovery using linear quadratic regulation and 
directly transcribed locally optimal belief space trajectories. Results characterizing the 
effectiveness of a ‘plan/re­plan’ strategy are given, showing relevant behaviours on grasp 
problems where prior knowledge acquisition is required. 15
The positive outcomes of this study lend credence to these approaches and their suitability for 
driving robotic control systems particularly in relation to grasping. This report provides very 
detailed definitions of Partially Observable Markov Decision Processes, belief systems and 
planning, and indicates that underactuated planning and control approaches could be a fruitful 
line of enquiry for future research.
6. Data Representation
Maaten, Laurens van der, and Geoffrey Hinton. "Visualizing data using t­
SNE." Journal of machine learning research, 9.Nov (2008): 2579­2605.
A variation of Stochastic Neighbour Embedding (Hinton and Roweis, 2002) offering easier 
optimisation and clearer visualisation of high­dimensional data. Datapoints have a location in a
two or three­dimensional map. Crowding is reduced so structures are seen at different scales. In
visualizing structures of very large data sets, t­SNE is demonstrated using random walks on 
neighbourhood graphs to “allow the implicit structure of all the data to influence the way in 
which a subset of the data is displayed.” 16  Performance is measured on a range of data sets and 
compared with several non­parametric visualization techniques, e.g.  Locally Linear Embedding
(t­SNE offers the best performance).
Visualization of high­dimensional data is an important problem in many different 
domains, and deals with data of widely varying dimensionality...Most of these 
techniques simply provide tools to display more than two data dimensions, and leave 
the interpretation of the data to the human observer. This severely limits the 
applicability of these techniques to real world data sets that contain thousands of high­
dimensional datapoints. 17
t­SNE computational/memory complexity is O(n2) but this approach “successfully visualizes 
large real­world data sets with limited computational demands.” 18  Our experiments on a variety
of data sets show that t­SNE outperforms existing state­of­the­art techniques for visualizing a 
variety of real­world data sets.
14 Platt Jr, Robert, et al (2010). Belief space planning assuming maximum likelihood observations. 
Computer Science and Artificial Intelligence Laboratory, Massachusetts Institute of Technology.
15 Platt Jr, Robert, et al (2010). Belief space planning assuming maximum likelihood observations. 
Computer Science and Artificial Intelligence Laboratory, Massachusetts Institute of Technology.
16 Ibid
17 Ibid
18 IbidFigure 4. shows t­SNE, Sammon mapping, Isomap, and LLE on COIL­20 data set. t­SNE 
accurately represents one­dimensional manifold of viewpoints as a closed loop. For objects 
which look similar from the front and the back, t­SNE distorts the loop so images of front and 
back are mapped to nearby points. For the four types of toy car in the COIL­20 data set (the 
four aligned “sausages” in the bottom­left of the t­ SNE map), the four rotation manifolds are 
aligned by the orientation of the cars to capture the high similarity between different cars at the
same orientation. This prevents t­SNE from keeping the four manifolds clearly separate. 
Figure 3 Visualisations of COIL-20 data
To grossly oversimplify, t­SNE offers us a method of data­visualisation by its nature more 
suited to analysis of highly dimensional entities such as CNNs. As my research project will 
focus very much on CNN training and optimisation, it is crucial to have analytical tools sharp 
enough to dissect the deep­learned models and data­sets generated; hence t­SNE recommends 
itself. There are many notably t­SNE interfaces which further refine and optimise its 
performance. 19  
19 Van Der Maaten, L., 2014. Accelerating t­SNE using tree­based algorithms. Journal of machine 
learning research, 15(1), pp.3221­3245.7. Fuzzy Logic
Berstecher, R. G., R. Palm, and H. Unbehauen. "An adaptive fuzzy sliding­mode 
controller for a robot arm." IFAC Proceedings Volumes 32.2 (1999): 500­505.
Presents an ‘adaptive sliding mode controller’, performance on a simulated two­link robot arm 
and the real time operation of a mobile three­link robot arm. Controller approach and 
heuristics­based linguistic adaptation is presented; mathematical description is defined. The 
algorithm uses linguistic fuzzy rules reflecting experienced human operation/adaptation. 
“Adaptation parameters are grouped into a parameter vector r. A linguistically defined 
adaptation law uses the switching variable SO” of the FSMC, its time derivative Sa, 
and the manipulated variable u in order to compute a resulting adaptation parameter 
change r. The analytic description of the adaptation law reveals similarities to 
conventional control theory and relates uncertainties in the system description with the 
expected adaptation parameter.” 20  
Through adaptation of non­linear control characteristics, an experiment testing reduction of a 
control chatter is shown to be suppressed and excellent performance of the tracking behaviour 
achieved. Due to the very small sampling time the research design is based on quasi­continuous
approach. For larger sampling times, the results suggest a discrete time approach would have 
been preferable.
The success of this applicatory experiment in Fuzzy Logic demonstrates its relevance as an 
easily implemented, viable method of robotic control. A fuzzy inference system could be useful 
in my project for determining preceptory interface channels when examining heaped scenes, 
enabling selection of the most appropriate computational approach e.g. object recognition, 
GQCNN or shape completion and the order in which they should be applied. 
8. Imaging
Fan, Xiaochuan Pan Yong, and Guang­Zhong Yang. "Medical imaging and augmented 
reality." (2006).
Statistics of Pose and Shape in Multi­object Complexes Using Principal Geodesic 
Analysis
The work presents modes, shape and pose variability of sets of multiple objects. Principal 
geodesic analysis (PGA) is the extension of a standard technique: principal component analysis 
(PCA) into the nonlinear Riemannian symmetric space of pose and our medial m­rep shape 
description, a space in which use of PCA would be incorrect [10]. Covering ‘decoupling’ of pose 
and shape in multi­object sets using different normalization settings and introducing new 
methods of describing the object pose statistics using a novel extension of PGA. These new pose 
20 Berstecher, R.G., Palm, R. and Unbehauen, H. (1999). An adaptive fuzzy sliding-mode controller for a
robot arm. IFAC Proceedings Volumes, 32(2), pp.500-505.statistics are combined with shape statistics to form more complete descriptions of multi­object 
complexes [10]. 
Definition:
An emerging field in medical imaging, statistical shape modelling constructs a compact and 
stable description of the mean and variability of a population. PCA is widely used for generating
shape models of variability. These models can provide understanding for processes of growth 
and disease observed in neuroimaging [10]. 21
Principle Geodesic Analysis: PGA performs a compression of the multi­object shape variability 
to a small set of major eigenmodes of deformation. The quality of compression can be evaluated 
with criteria compactness, sensitivity and specificity. As a preliminary test, the multi­object 
sets are projected into the shape space of the eigenmodes  λ i, giving weights in the shape space 
describing deviation of shapes from the mean. Weight vectors represent a multi­object shape 
set. PGA is on the entire set of objects for four subject groups, ensuring projection into the same 
geometric domain for all subjects [10].
Figure 4.
Key issues addressed are the extraction of key features representing both shape and pose of 
object sets and calculation of mean and variability via Riemannian metrics. The current results 
suggest that after removing global scale, longitudinal data of the same subject cluster closely in 
the PGA space and thus that longitudinal shape change is smaller than shape variability across
subjects ­the hypothesis shown in Fig. 5. 
This offers the analytical power of generalising best­fit shapes over classes of objects with subtle
variations, providing a method for increasing grasp robustness incorporating knowledge of both 
perceived shape and average fit shapes based on prior data. Having this, the grasp could 
theoretically have a higher chance of success as irregularities caused by noise would be 
distinguishable from the most probable shape of the object. 
Multi­scale Voxel­Based Morphometry Via Weighted Spherical Harmonic 
Representation
Addresses optimal image registration for Voxel­based morphometry (VBM) (used in quantifying 
grey matter of the human brain). Presents a novel multi­scale VBM using the weighted 
spherical harmonic (SPHARM) representation to address the issue. The weighted­SPHARM 
provides smooth functional representation of true unknown cortical boundary. The grey matter 
tissue density is constructed using the Euclidean distance map from a voxel to the estimated 
21 [Please refer to appendix 2 for transcription containing a detailed definition of PGA if required] smooth cortical boundary. The methodology is applied in localizing abnormal cortical regions in 
a group of autistic subjects [10].
Definition:
Voxel­based morphometry (VBM) is a fully automated image analysis technique starting with 
normalizing structural MRIs and segmenting to white/grey matter and cerebrospinal fluid 
(CSF) based on a Gaussian mixture model. Resulting density maps are warped into a 
normalized space and the density compared across subjects. Weighted­SPHARM generalizes the
traditional SPHARM by weighting each spherical harmonic basis such that the resulting 
representation becomes the solution of an isotropic diffusion equation on a unit sphere.
Figure
Figure 5.
7. Multi-scale representation of surface normalisation. α =0 shows
the surface of one particular subject while α = 1 is the average surface of
24 subjects. A α increases the amount of registration increases towards
the average surface.
The mathematical representation of the weighted­SPHARM based surface­to­surface 
registration enables construction of trajectory of the deformation field. This trajectory is used as
a parameter for controlling the amount of image registration in a multi­scale fashion. The 
optimal VBM is chosen giving most discrimination between the two clinical groups.
Similarly to the first article from this publication, we are presented with a method over 
generalising morphology in relation to averages determined via sets. What this particular 
instance offers could be thought of as analogous to a method for decreasing resolution. In 
removing the need to rely on high resolution textural granularity of images for accuracy, a 
slightly ‘fuzzier/smoother’ image can be analysed based on known ‘lines of best fit.’ Having to 
render fewer surfaces in analysing perceptual data and grasp viability has obvious performance 
gains computationally and could reduce test benchmarks significantly if translatable to 
GQCNNs and Dex­Net ‘esque’ projects.    
9. Machine Learning
He, Kaiming, et al. "Deep residual learning for image recognition." Proceedings of the 
IEEE conference on computer vision and pattern recognition. 2016.
Residual learning frameworks facilitate training of networks substantially deeper than 
previously attempted. Layers are reformulated as learning residual functions referencing layer inputs, instead of learning unreferenced functions. Residual networks are shown to be easier to 
optimize, increasing accuracy via depth. 22  On ‘ImageNet’ dataset, residual nets are “evaluated 
with depth of up to 152 layers—8× deeper than VGG nets but still having lower complexity.” 23
Residual nets achieve 3.57% error on ImageNet, 24  and are compared against CIFAR­10 with 100
and 1000 layers. Due to our extremely deep representations, a 28% relative improvement on the
COCO object detection dataset is obtained. 25 
Deep convolutional neural networks have led to breakthroughs for image classification. 26  Recent
evidence reveals importance of network depth, and leading results [3] on the ImageNet dataset 
all exploit ‘very deep’ models with a depth of sixteen to thirty. Other nontrivial visual 
recognition tasks have also benefited from very deep models. The problem of 
vanishing/exploiting gradients, however has been largely addressed by normalized initialization
and intermediate normalization layers [3], enabling networks with tens of layers to start 
converging for stochastic gradient descent (SGD) with backpropagation [3].
Baseline 34­layer ResNets achieved a competitive level of accuracy. The 152­layer ResNet has a 
single­model top­5 validation error of 4.49%. This single­model result outperforms all previous 
results. Combining six models of different depth to form an ensemble (only with two 152­layer 
ones at the time of submission). This leads to 3.57% top­5 error on the test set (Table 5).
Our method has good generalization performance on other recognition tasks. Most remarkably, 
on the challenging COCO dataset, a 6.0% increase in COCO’s standard metric (mAP@[.5, .95]), 
which is a 28% relative improvement. This gain is solely due to the learned representations.
There are very clear analogues between the image recognition layers in robotic grasping and 
general object detection CNNs which are becoming more common place. The efficiency of 
computation is key in lending credence to the use of CNNs in industrial settings as opposed to 
simpler algorithms. Residual networks could offer the time­performance efficiency required in 
grasp planning required for industrial adoption.  Please see Fig.7 for comparative structural 
representations of residual networks and the depth/efficiency trade­offs and performance gains 
on offer.
22 On ‘ImageNet’ dataset, residual nets are “evaluated with depth of up to 152 layers—8× 
deeper than VGG nets but still having lower complexity.” 23
23 He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. 
In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770­778).
24 This result won the 1st place on the ILSVRC 2015 classification task and 1st places on the tasks of 
ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation.
25 He, K., Zhang, X., Ren, S. and Sun, J. (2016).
26 IbidFigure 6.10. Results
Results indicate that, as expected, robotic grasping is characterised by its interdisciplinarity 
within and outside of Computer Science, drawing expertise from highly focused research areas 
(computer vision, electronics, deep­learning and many other) to enable efficiency in specialised 
applications e.g. industrial or clinical, with varying classifications of agent architecture: 
deliberative, reactive etc.  
Using CCLP categories and my aim of providing functional performance optimisation to deep­
learned point­cloud grasping vis­à­vis Dex­Net as a focusing rubric, selection of the most 
appropriate methods for achieving this has recommended: 
1.
2.
3.
4.
5.
Shape completion
Object recognition
t­SNE
Inverse kinematics
Optimisation (of algorithms, CNNs, parallel processing)
These methods will be given respective ordering of priority in my research planning and 
timeline. Fusing shape completion and grasp planning will be the main objective of my research
project, if deliverable the subsequent priorities will be explored as adjuncts sequentially and 
have been given a provisional timeline. 
11. Conclusion
As has been shown extensively in the articles above, occlusion is one of the most challenging 
obstacles in the robotic manipulation of heaped objects. It is easy to see the benefits progress in 
the area would provide: an adaptable interface between the world and robotic systems far more 
versatile than previously seen. 
The projection of shape dimensions into the non­visible dimension of sensory input is a growing 
field, owing to the insights the current research offers, there are many avenues to explore with 
regard to theory, software and experimental data. 27  The cited paper and software repositories 
mentioned would provide a firm basis for training shape prediction CNNs suited to industrial 
domains as intended in my project brief. This will be hybridised with techniques and processes 
from Dex­Net, giving enhanced functionality and (if successful) improved performance accuracy 
in light of these capabilities. 
27 Dai, A., Qi, C.R. and Nießner, M., 2017, July. Shape completion using 3d­encoder­predictor cnns and 
shape synthesis. In Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR) (Vol. 3).12. Bibliography
[1] Chung, M.K., Shen, L., Dalton, K.M. and Davidson, R.J., 2006, August. Multi­scale voxel­
based morphometry via weighted spherical harmonic representation. In International Workshop
on Medical Imaging and Virtual Reality (pp. 36­43). Springer, Berlin, Heidelberg.
[2] Dai, A., Qi, C.R. and Nießner, M., 2017, July. Shape completion using 3d­encoder­predictor 
cnns and shape synthesis. In Proc. IEEE Conf. on Computer Vision and Pattern Recognition 
(CVPR) (Vol. 3).
[3] He, K., Zhang, X., Ren, S. and Sun, J., 2016. Deep residual learning for image recognition. 
In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770­778).
[4] Maaten, L.V.D. and Hinton, G., 2008. Visualizing data using t­SNE. Journal of machine 
learning research, 9(Nov), pp.2579­2605.
[5] Mahler, J. and Goldberg, K., 2017, October. Learning deep policies for robot bin picking by 
simulating robust grasping sequences. In Conference on Robot Learning (pp. 515­524).
[6] Mahler, J., Liang, J., Niyaz, S., Laskey, M., Doan, R., Liu, X., Ojea, J.A. and Goldberg, K., 
2017. Dex­net 2.0: Deep learning to plan robust grasps with synthetic point clouds and analytic 
grasp metrics. arXiv preprint arXiv:1703.09312.
[7] Mahler, J., Matl, M., Liu, X., Li, A., Gealy, D. and Goldberg, K., Dex­Net 3.0: Computing 
Robust Vacuum Suction Grasp Targets in Point Clouds using a New Analytic Model and Deep 
Learning.
[8] Mahler, J., Pokorny, F.T., Hou, B., Roderick, M., Laskey, M., Aubry, M., Kohlhoff, K., 
Kröger, T., Kuffner, J. and Goldberg, K., 2016, May. Dex­net 1.0: A cloud­based network of 3d 
objects for robust grasp planning using a multi­armed bandit model with correlated rewards. 
In Robotics and Automation (ICRA), 2016 IEEE International Conference on (pp. 1957­1964). 
IEEE.
[9] Platt Jr, R., Tedrake, R., Kaelbling, L. and Lozano­Perez, T., 2010. Belief space planning 
assuming maximum likelihood observations.
[10] Styner, M., Gorczowski, K., Fletcher, T., Jeong, J.Y., Pizer, S.M. and Gerig, G., 2006, 
August. Statistics of pose and shape in multi­object complexes using principal geodesic analysis.
In International Workshop on Medical Imaging and Virtual Reality (pp. 1­8). Springer, Berlin, 
Heidelberg.12.5 Appendix
1.
X = set of states (object shape/pose)  →  Xt (x @ time t) = O t + poses
U = Set of actions (gripper poses)  →  Ut : 4­DOF grip pose (p,  θ , d) /* p = C,  θ  = gripper 
orientation in image space, d = grasp depth (distance of 3D grasp centre from image 
place)*/
Y = Set of observations (point clouds)  →  Yt specified as HxWx3[ ] representing 3D points
in depth camera
R = reward function  →  mt = |Ot| (number of objects left)  →  R (xt, ut, xt+1) = 1  ≡  mt+1 
< mt.
P0 = Initial state distribution (heap)  →  models: object geometry, camera friction
parameter constants  →   P0 = product of distributions on:
1. object count (m): Poisson distribution with mean λ
2. object heap (o): uniform distribution over 3D triangular wire meshes and poses 
from which each mesh is dropped into the heap, meshes = {M0,.. Mm­1}
3. Depth cam (c)
4. Coulomb friction ( α ): truncated Gaussian constrained to [0,1]
P0 is sampled via:
1. § m, x  ∈  a
2. § planar pose (C|O), planar offset (C|x  ∈  a)
3. Drop from h0 until V=0  ≡  (C| x  ∈  a) < W
Ƥ   = Next state distribution (heap n)  →  Mi  ∈  Xt (1 st  pick) when Ut, success measured via
S(Xt,Ut) ∈ {0,1}, measuring whether Ut collision free (bool) & Mi resistance < я
S = 1  ≡   δ  = 0.002 & gripper obstruction free, if S( Xt,Ut) == 1 {Xt+1 = f(Xt , Ut, I)}  →  
returns X resulting from dynamic simulation of heap (O) as object Mi
q = Sensor noise distribution, depth proportional noise modelled with Gamma 
distribution
T = fixed maximum time horizon
a = Set of 3D CAD models (Ot)
§ = Sampled quantaC = Centre node [x, y, z]
W = World edge [x, y]
я = Resistance threshold of external wrenches
Please refer to section 3.3 of Mahler & Goldberg (Bin­Picking) for details of policy 
mapping point cloud observations to actions  πθ (yt) = ut, and parametrizing via vector of 
neural network weights  θ . The policy learning objective is given in correspondence with 
maximisation of successful object retrieval.
2.
“Deformable shape models represent the underlying geometry of the anatomy and then 
use a statistical analysis to describe the variability of that geometry. Several different 
geometric representations other than m­reps have been used to model anatomy, such as 
landmarks [7], dense collection of boundary points [8], or spherical harmonic 
decompositions [9]. Another shape variability approach focuses on the analysis of 
deformation maps [10,3,11,12]. A fundamental difficulty in statistical shape modelling is 
the high dimensionality of the set of features with a relatively small sample size, 
typically in the range of 20 to 50 in neuroimaging studies. This problem is even more 
evident for modelling sets of multiple objects. The analysis of transformation fields has to
cope with the high dimensionality of the transformation, which renders the computation 
of the PCA basically unstable in respect to the training set. Adding or removing a single 
subject from the training set results in strikingly different principal components. In most 
shape modelling approaches, the underlying geometry is parameterized as an Euclidean 
feature space. As Davis and Joshi [13] note, the space of diffeomorphism is a curvilinear 
space. Treating it as an Euclidean space is a linear simplification of a higher 
dimensional, curvilinear problem. For medial descriptions, as well as for descriptions of 
pose, the feature space clearly contains elements of a non­Euclidean vector space. These 
features need to be parameterized in a nonlinear Riemannian symmetric space. We will 
use curved statistics for these parameters with modelling major modes of deformations 
via principle geodesic analysis (PGA) [14], a nonlinear extension of PCA. This paper 
summarizes work in progress towards an efficient and compact representation and 
statistical analysis of sets of objects. We choose the sampled medial m­rep representation 
and a statistical framework based on Riemannian metrics. The driving application is a 
longitudinal paediatric neuroimaging study.”[ 1]