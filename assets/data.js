// Manuscript main tables. Deltas precede rounding. ESI has single-task scores only.
const gym = {
  names: {libero: 'LIBERO-PRO', dojo: 'RoboDojo'},
  videos: [
    ['tower','dojo','Build a tower','0:36'],
    ['cabinet','libero','Move a bowl to the cabinet','0:35'],
    ['bowls','dojo','Stack the bowls','0:12'],
    ['basket','libero','Pack the basket','0:43'],
    ['blocks','dojo','Stack the blocks','0:11'],
    ['carton','libero','Place the box in the basket','0:17'],
    ['tubes','dojo','Insert the tubes','0:12'],
    ['bowl','libero','Move the black bowl','0:23']
  ],
  // Development and held-out episodes from one recorded ReWeave run. 20 control steps per second.
  traces: [
    [1,230,false,158,true,'This scene informed the update. V1 succeeds with 72 steps to spare.'],
    [21,230,false,146,true,'V1 places the bowl correctly in an unseen scene where V0 ran out of time.'],
    [29,197,true,230,false,'The update introduced a new failure on this held-out scene, even as the overall score improved.'],
    [26,230,false,230,false,'Neither version completes the placement on this held-out scene within 230 steps.']
  ],
  pairs: [
    ['Spatial','libero','Move the bowl on the cookie box to the plate','Move the bowl next to the ramekin to the plate','The robot needs the same grasp but must find the bowl using a different spatial cue.'],
    ['Goal','libero','Put the bowl in the top drawer','Place the bowl on the cabinet','Both tasks require carrying a bowl. Only one requires opening a drawer.'],
    ['Long','libero','Turn on the stove','Turn on the stove and place the moka pot on it','The longer sequence adds a second manipulation goal after the knob turn.'],
    ['Object','libero','Put the butter in the basket','Put the ketchup in the basket','The destination stays fixed. The new object changes the grasp geometry.'],
    ['Stacking','dojo','Stack the blocks','Stack the bowls','The robot needs to align both objects, but bowls nest and blocks balance.'],
    ['Grasping','dojo','Pick up an object','Sort objects by category','Sorting adds a category decision to the pickup skill.'],
    ['Memory','dojo','Cover the blocks','Press a button a specified number of times','One task requires recalling a location. The other requires keeping count.']
  ],
  // Single: zero, final, change, best, IG, IS, EI, tokens. Transfer: w/o zero, w/o final, w/ zero, w/ final, back, FWT, AG, AG-FWT, BWT.
  results: {
    libero: [
      ["ASPIRE","Claude Opus 5.5",[12.5,99.2,86.7,99.2,0.99,0.324,0.194,41.31],[12.5,99.2,70.0,99.2,99.2,57.5,0.0,-57.5,0.0]],
      ["ASPIRE","DeepSeek-V4.1-Flash",[0.6,91.1,90.5,95.8,0.958,0.389,0.239,49.65],[0.6,91.1,37.5,69.0,38.7,36.9,-22.0,-58.9,-52.4]],
      ["HarnessPAI","GPT-6.2 Astra",[1.7,99.2,97.5,99.2,0.992,0.223,0.0,4.69],[1.7,99.2,15.8,100.0,99.2,14.2,0.8,-13.3,0.0]],
      ["HarnessPAI","DeepSeek-V4.1-Flash",[0.0,99.2,99.2,99.2,0.992,0.375,0.08,23.73],[0.0,99.2,0.0,97.5,98.3,0.0,-1.7,-1.7,-0.8]],
      ["RPent","GPT-6.2 Astra",[46.7,75.0,28.3,75.8,0.528,null,null,5.45],[46.7,75.0,60.8,82.5,73.3,14.2,7.5,-6.7,-1.7]],
      ["RPent","DeepSeek-V4.1-Flash",[44.2,80.0,35.8,81.7,0.739,null,null,16.85],[44.2,80.0,56.7,81.7,90.0,12.5,1.7,-10.8,10.0]],
      ["ReWeave","GPT-6.2 Astra",[76.7,92.5,15.8,95.8,0.732,0.293,0.083,26.75],[76.7,92.5,88.3,96.7,95.8,11.7,4.2,-7.5,3.3]],
      ["ReWeave","DeepSeek-V4.1-Flash",[80.8,99.2,18.3,99.2,0.98,0.495,0.006,73.54],[80.8,99.2,89.2,99.2,99.2,8.3,0.0,-8.3,0.0]],
      ["Zetta","GPT-6.2 Astra",[43.3,44.2,0.8,44.2,0.033,0.085,0.007,9.22],[43.3,44.2,42.5,44.2,44.2,-0.8,0.0,0.8,0.0]],
      ["Zetta","DeepSeek-V4.1-Flash",[55.0,62.5,7.5,84.2,0.536,0.137,0.127,6.07],[55.0,62.5,53.3,53.3,63.3,-1.7,-9.2,-7.5,0.8]]
    ],
    dojo: [
      ["ASPIRE","Claude Opus 5.5",[4.5,65.2,60.6,66.7,0.651,0.324,0.056,148.93],[4.5,65.2,14.4,74.4,55.6,9.9,9.3,-0.6,-9.6]],
      ["ASPIRE","DeepSeek-V4.1-Flash",[3.0,35.7,32.7,44.1,0.422,0.143,0.058,128.3],[3.0,35.7,15.6,52.2,54.4,12.5,16.5,4.0,18.7]],
      ["HarnessPAI","GPT-6.2 Astra",[0.0,92.6,92.6,93.7,0.937,0.324,0.029,88.14],[0.0,92.6,12.0,75.9,65.6,12.0,-16.7,-28.7,-27.0]],
      ["HarnessPAI","DeepSeek-V4.1-Flash",[0.0,61.4,61.4,61.4,0.614,0.262,0.04,236.67],[0.0,61.4,8.3,79.5,50.8,8.3,18.2,9.8,-10.6]],
      ["EmbodiedEvo","GPT-6.2 Astra",[77.0,82.6,5.6,82.6,0.467,null,null,6.95],[77.0,82.6,64.8,81.1,72.6,-12.2,-1.5,10.7,-10.0]],
      ["EmbodiedEvo","DeepSeek-V4.1-Flash",[31.0,58.1,27.2,62.6,0.519,null,null,30.39],[31.0,58.1,44.0,61.1,65.9,13.1,2.9,-10.2,7.8]],
      ["RPent","GPT-6.2 Astra",[81.1,74.8,-6.3,81.1,0.0,null,null,21.2],[81.1,74.8,64.4,73.3,63.3,-16.7,-1.5,15.2,-11.5]],
      ["RPent","DeepSeek-V4.1-Flash",[15.9,53.9,38.0,53.9,0.451,null,null,32.38],[15.9,53.9,57.8,70.0,63.3,41.9,16.1,-25.8,9.4]],
      ["ReWeave","GPT-6.2 Astra",[82.2,88.9,6.7,93.3,0.639,0.252,0.149,142.19],[82.2,88.9,83.3,84.4,87.8,1.1,-4.4,-5.6,-1.1]],
      ["ReWeave","DeepSeek-V4.1-Flash",[48.9,72.2,23.3,76.7,0.544,0.287,0.051,221.51],[56.7,86.7,40.0,88.3,38.3,-16.7,1.7,18.3,-31.7]],
      ["ESI","GPT-6.2 Astra",[42.2,65.6,23.3,72.2,0.504,0.284,0.107,312.69],null],
      ["ESI","DeepSeek-V4.1-Flash",[7.8,22.2,14.4,27.8,0.225,0.292,0.089,433.33],null]
    ]
  }
};
